#!/usr/bin/env python3
"""
Resilient, resumable, parallel Materials Project CIF downloader & Niggli filter.
Step 1: Fetch & cache all non-deprecated material_ids (lightweight, ~15s).
Step 2: Fetch structures in batches of 500 IDs with automatic retry/backoff,
        filtering & writing standardized Niggli CIFs after every batch via
        32 parallel workers (exact OpenAlphaDiffract downloader.py logic).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import downloader as orig_dl

_G_FILTERS = None
_G_SYMPREC = 0.01
_G_ANGLE_TOL = 5.0
_G_OUT_DIR = None


def _init_worker(filters, symprec, angle_tol, out_dir):
    global _G_FILTERS, _G_SYMPREC, _G_ANGLE_TOL, _G_OUT_DIR
    _G_FILTERS = filters
    _G_SYMPREC = symprec
    _G_ANGLE_TOL = angle_tol
    _G_OUT_DIR = Path(out_dir)


def _process_one(item):
    mat_id, struct_dict = item
    if not mat_id or not struct_dict:
        return "error"
    out_path = _G_OUT_DIR / f"{mat_id}.cif"
    if out_path.exists():
        return "skipped"
    try:
        original_struct = Structure.from_dict(struct_dict)

        max_volume = _G_FILTERS.get("max_volume")
        if max_volume is not None and original_struct.volume > float(max_volume) * 4.5:
            return "filtered"

        if bool(_G_FILTERS.get("require_spacegroup_stability", False)):
            symprecs_list = _G_FILTERS.get("symprecs") or [0.01, 0.05, 0.1]
            angle_tols_list = _G_FILTERS.get("angle_tolerances") or [0.1, 1.0, 2.5, 5.0]
            grid = orig_dl.compute_spacegroup_grid(original_struct, symprecs_list, angle_tols_list)
            flat = [x for row in grid for x in row if isinstance(x, int)]
            if not flat or flat[0] <= 0 or len(set(flat)) != 1:
                return "filtered"

        std_struct = orig_dl.niggli_reduce(
            original_struct, symprec=_G_SYMPREC, angle_tolerance=_G_ANGLE_TOL
        )
        sga_conv = SpacegroupAnalyzer(
            original_struct, symprec=_G_SYMPREC, angle_tolerance=_G_ANGLE_TOL
        )
        sg_num = sga_conv.get_space_group_number()

        if bool(_G_FILTERS.get("check_reduced_cell_consistency", False)) and sg_num:
            rtol = float(_G_FILTERS.get("rtol", 1e-3))
            vmax = _G_FILTERS.get("max_volume")
            if not orig_dl.check_reduced_cell_consistency(
                original_struct,
                sg_num,
                symprec=_G_SYMPREC,
                angle_tolerance=_G_ANGLE_TOL,
                rtol=rtol,
                vmax=vmax,
            ):
                return "filtered"

        if not orig_dl.passes_filters(std_struct, _G_FILTERS):
            return "filtered"

        orig_dl._write_cif_from_struct(
            std_struct,
            out_path,
            sg_num=sg_num,
            sg_symbol=sga_conv.get_space_group_symbol(),
        )
        return "downloaded"
    except Exception:
        return "error"


def _fetch_all_ids(api_key: str, cache_path: Path):
    if cache_path.is_file():
        with open(cache_path, "r") as f:
            ids = json.load(f)
        print(f"[MP] Loaded {len(ids)} cached material_ids from {cache_path}", flush=True)
        return ids

    print("[MP] Fetching all non-deprecated material_ids...", flush=True)
    for attempt in range(5):
        try:
            with MPRester(api_key, monty_decode=False, use_document_model=False) as mpr:
                docs = mpr.materials.summary.search(
                    deprecated=False,
                    fields=["material_id"],
                    chunk_size=1000,
                )
                ids = sorted({d["material_id"] for d in docs if d.get("material_id")})
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(ids, f)
            print(f"[MP] Cached {len(ids)} material_ids to {cache_path}", flush=True)
            return ids
        except Exception as e:
            print(f"[MP] ID fetch attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Failed to fetch material_ids after 5 attempts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--id-cache", default="/tmp/alphadiffract/mp_ids.json")
    p.add_argument("--done-log", default="/tmp/alphadiffract/mp_processed.txt")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=500)
    args = p.parse_args()

    cfg = orig_dl.load_config(Path(args.config))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = cfg.get("filters", {}) or {}
    rep = cfg.get("representation", {}) or {}
    symprec = float(rep.get("symprec", 0.01))
    angle_tol = float(rep.get("angle_tolerance", 5.0))
    api_key = orig_dl.get_api_key()

    all_ids = _fetch_all_ids(api_key, Path(args.id_cache))

    # Track already-handled IDs (both downloaded and filtered) for instant resume
    done_log = Path(args.done_log)
    done_ids = set()
    if done_log.is_file():
        with open(done_log, "r") as f:
            for line in f:
                s = line.strip()
                if s:
                    done_ids.add(s)
    # Also mark existing CIFs on disk
    for fp in out_dir.glob("*.cif"):
        done_ids.add(fp.stem)

    pending = [mid for mid in all_ids if mid not in done_ids]
    print(f"[MP] Total={len(all_ids)} AlreadyDone={len(done_ids)} Pending={len(pending)}", flush=True)
    if not pending:
        print("[MP] All structures already processed!")
        return

    counts = {"downloaded": 0, "skipped": 0, "filtered": 0, "error": 0}
    t0 = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(filters, symprec, angle_tol, str(out_dir)),
    ) as ex, MPRester(api_key, monty_decode=False, use_document_model=False) as mpr:
        for start in range(0, len(pending), args.batch_size):
            batch_ids = pending[start : start + args.batch_size]
            docs = None
            for attempt in range(6):
                try:
                    docs = mpr.materials.summary.search(
                        material_ids=batch_ids,
                        fields=["material_id", "structure"],
                        chunk_size=len(batch_ids),
                    )
                    break
                except Exception as e:
                    wait_s = min(60, 5 * (attempt + 1))
                    print(f"[MP] Batch {start} attempt {attempt+1} error: {e}; sleeping {wait_s}s", flush=True)
                    time.sleep(wait_s)
            if docs is None:
                print(f"[MP] Skipping failed batch at {start} ({len(batch_ids)} ids)", flush=True)
                counts["error"] += len(batch_ids)
                continue

            items = [(d.get("material_id"), d.get("structure")) for d in docs]
            results = list(ex.map(_process_one, items, chunksize=16))
            with open(done_log, "a") as df:
                for (mid, _), res in zip(items, results):
                    counts[res] += 1
                    if mid and res in ("downloaded", "skipped", "filtered"):
                        df.write(mid + "\n")

            done_now = start + len(batch_ids)
            if done_now % 5000 == 0 or done_now == len(pending):
                dt = time.time() - t0
                rate = done_now / max(dt, 1e-6)
                eta_m = (len(pending) - done_now) / max(rate, 1e-6) / 60.0
                print(
                    f"[MP] {done_now}/{len(pending)} ({done_now*100/len(pending):.1f}%) | "
                    f"dl={counts['downloaded']} filt={counts['filtered']} err={counts['error']} | "
                    f"rate={rate:.1f}/s ETA={eta_m:.1f}m",
                    flush=True,
                )

    print(f"[MP] FINISHED in {(time.time()-t0)/60:.1f}m: {counts}", flush=True)


if __name__ == "__main__":
    main()
