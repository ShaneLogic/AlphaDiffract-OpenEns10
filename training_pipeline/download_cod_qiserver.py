#!/usr/bin/env python3
"""
Direct, resumable, 4-stage COD Inorganic Experimental CIF Downloader & Cleaner
using the official University of Granada COD mirror (https://qiserver.ugr.es/cod/).

Downloads candidate inorganic COD IDs (noC + C_noH + AMCSD 9xxxxxx) directly on a800-24,
inspects raw CIF quality tags, applies chemically exact inorganic bond check + physical
geometry check + exact OpenAlphaDiffract SpacegroupAnalyzer/Niggli reduction, and writes
ONLY standardized clean `cod_<id>.cif` files to disk.
"""
import argparse
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pymatgen.core import Structure, DummySpecies
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import downloader as orig_dl
from clean_cod_parquet import _is_inorganic_structure

warnings.filterwarnings("ignore")

_G_OUT_DIR = None
_G_FILTERS = None
_G_MAX_RALL = 0.15


def _init_worker(out_dir, filters, max_rall):
    global _G_OUT_DIR, _G_FILTERS, _G_MAX_RALL
    _G_OUT_DIR = Path(out_dir)
    _G_FILTERS = filters
    _G_MAX_RALL = max_rall


_RE_RALL = re.compile(r"^\s*_refine_ls_R_factor_all\s+([0-9.]+)", re.MULTILINE)
_RE_DUP = re.compile(r"^\s*_cod_duplicate_entry\s+\d+", re.MULTILINE)
_RE_ERR = re.compile(r"^\s*_cod_error_flag\s+(errors|retracted|warnings)", re.MULTILINE | re.IGNORECASE)
_RE_THEO = re.compile(r"^\s*_cod_struct_determination_method\s+['\"]?theoretical", re.MULTILINE | re.IGNORECASE)


def _clean_single_cif(item):
    cod_id, cif_text = item
    out_path = _G_OUT_DIR / f"cod_{cod_id}.cif"
    if out_path.exists():
        return (cod_id, "skipped")
    if not cif_text or "_atom_site_fract_x" not in cif_text:
        return (cod_id, "no_coords")

    # Stage 1: CIF tag metadata QC
    if _RE_DUP.search(cif_text):
        return (cod_id, "duplicate")
    if _RE_ERR.search(cif_text):
        return (cod_id, "cod_flagged")
    if _RE_THEO.search(cif_text):
        return (cod_id, "theoretical")
    m_r = _RE_RALL.search(cif_text)
    if m_r:
        try:
            if float(m_r.group(1)) > _G_MAX_RALL:
                return (cod_id, "high_r")
        except ValueError:
            pass

    # Stage 2 & 3: pymatgen parse + inorganic + geometry
    try:
        struct = Structure.from_str(cif_text, fmt="cif")
    except Exception:
        return (cod_id, "parse_err")

    try:
        if not struct.is_ordered:
            return (cod_id, "disordered")
        if len(struct) == 0 or len(struct) > 500:
            return (cod_id, "too_large")
        if struct.volume <= 0 or struct.volume >= 100000:
            return (cod_id, "vol_out")
        for sp in struct.composition.elements:
            if isinstance(sp, DummySpecies):
                return (cod_id, "bad_elem")
        struct.remove_oxidation_states()

        if not _is_inorganic_structure(struct):
            return (cod_id, "organic")

        if len(struct) > 1:
            dmat = struct.distance_matrix.copy()
            np.fill_diagonal(dmat, np.inf)
            if float(np.min(dmat)) < 0.5:
                return (cod_id, "collision")

        # Stage 4: exact OpenAlphaDiffract filter + Niggli reduction
        symprecs_list = _G_FILTERS["symprecs"]
        angle_tols_list = _G_FILTERS["angle_tolerances"]
        grid = orig_dl.compute_spacegroup_grid(struct, symprecs_list, angle_tols_list)
        flat = [x for row in grid for x in row if isinstance(x, int)]
        if not flat or flat[0] <= 0 or len(set(flat)) != 1:
            return (cod_id, "sg_unstable")

        std_struct = orig_dl.niggli_reduce(struct, symprec=0.01, angle_tolerance=5.0)
        sga_conv = SpacegroupAnalyzer(struct, symprec=0.01, angle_tolerance=5.0)
        sg_num = sga_conv.get_space_group_number()
        if not sg_num or sg_num <= 0:
            return (cod_id, "sg_fail")

        if not orig_dl.check_reduced_cell_consistency(
            struct, sg_num, symprec=0.01, angle_tolerance=5.0, rtol=1e-3, vmax=100000
        ):
            return (cod_id, "niggli_inconsistent")

        if not orig_dl.passes_filters(std_struct, _G_FILTERS):
            return (cod_id, "base_filter")

        orig_dl._write_cif_from_struct(
            std_struct, out_path, sg_num=sg_num, sg_symbol=sga_conv.get_space_group_symbol()
        )
        return (cod_id, "kept")
    except Exception:
        return (cod_id, "proc_err")


def _make_session(pool_size: int) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "OpenAlphaDiffract-Research/1.0"})
    return s


def _fetch_cif(session: requests.Session, base_url: str, cod_id: str):
    url = f"{base_url.rstrip('/')}/{cod_id}.cif"
    try:
        r = session.get(url, timeout=20)
        if r.status_code == 200 and len(r.text) > 50:
            return (cod_id, r.text)
    except Exception:
        pass
    return (cod_id, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id-files", nargs="+", required=True, help="List files with one COD ID per line")
    p.add_argument("--base-url", default="https://qiserver.ugr.es/cod")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--done-log", default="/tmp/alphadiffract/cod_processed.txt")
    p.add_argument("--http-workers", type=int, default=24)
    p.add_argument("--cpu-workers", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=400)
    p.add_argument("--max-rall", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_log = Path(args.done_log)
    done_log.parent.mkdir(parents=True, exist_ok=True)

    # Load unique candidate COD IDs
    all_ids = set()
    for fp in args.id_files:
        if not Path(fp).is_file():
            continue
        with open(fp, "r") as f:
            for line in f:
                s = line.strip()
                if s.isdigit():
                    all_ids.add(s)
    all_ids = sorted(all_ids)
    if args.limit > 0:
        all_ids = all_ids[: args.limit]

    done_ids = set()
    if done_log.is_file():
        with open(done_log, "r") as f:
            for line in f:
                s = line.strip()
                if s:
                    done_ids.add(s)
    for fp in out_dir.glob("cod_*.cif"):
        done_ids.add(fp.stem.replace("cod_", ""))

    pending = [cid for cid in all_ids if cid not in done_ids]
    print(f"[COD] Total candidates={len(all_ids)} AlreadyDone={len(done_ids)} Pending={len(pending)}", flush=True)
    if not pending:
        print("[COD] All candidates already processed!")
        return

    filters = {
        "max_atoms": 500,
        "max_volume": 100000,
        "require_spacegroup_stability": True,
        "symprecs": [0.01, 0.05, 0.1],
        "angle_tolerances": [0.1, 1.0, 2.5, 5.0],
        "check_reduced_cell_consistency": True,
        "rtol": 1e-3,
    }

    session = _make_session(args.http_workers + 4)
    counts = {}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.http_workers) as http_ex, ProcessPoolExecutor(
        max_workers=args.cpu_workers,
        initializer=_init_worker,
        initargs=(str(out_dir), filters, args.max_rall),
    ) as cpu_ex:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            futs = [http_ex.submit(_fetch_cif, session, args.base_url, cid) for cid in batch]
            fetched = []
            http_fail = 0
            for fut in as_completed(futs):
                cid, txt = fut.result()
                if txt is None:
                    http_fail += 1
                else:
                    fetched.append((cid, txt))
            counts["http_fail"] = counts.get("http_fail", 0) + http_fail

            if fetched:
                results = list(cpu_ex.map(_clean_single_cif, fetched, chunksize=16))
                with open(done_log, "a") as df:
                    for cid, status in results:
                        counts[status] = counts.get(status, 0) + 1
                        df.write(f"{cid}\n")

            done_now = start + len(batch)
            if done_now % 2000 == 0 or done_now == len(pending):
                dt = time.time() - t0
                rate = done_now / max(dt, 1e-6)
                eta_m = (len(pending) - done_now) / max(rate, 1e-6) / 60.0
                print(
                    f"[COD] {done_now}/{len(pending)} ({done_now*100/len(pending):.1f}%) | "
                    f"kept={counts.get('kept',0)} disord={counts.get('disordered',0)} "
                    f"org={counts.get('organic',0)} sg_unst={counts.get('sg_unstable',0)} "
                    f"http_fail={counts.get('http_fail',0)} | rate={rate:.1f}/s ETA={eta_m:.1f}m",
                    flush=True,
                )

    print(f"[COD] FINISHED in {(time.time()-t0)/60:.1f}m: {counts}", flush=True)


if __name__ == "__main__":
    main()
