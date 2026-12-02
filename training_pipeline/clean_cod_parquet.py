#!/usr/bin/env python3
"""
4-stage COD Inorganic Experimental Crystal Structure Cleaning Pipeline.
Reads `cod_full.parquet` (LMucko/crystallography-open-database, CC0) row-group by row-group
so peak RAM stays low and zero intermediate 500k raw CIF files are written to disk.

Stages:
  1. COD metadata filter (has coordinates, NOT has disorder, duplicateof is null,
     method != 'theoretical', status clean, 0 < vol < 100000, Rall <= 0.15).
  2. Inorganic chemical filter (keeps non-C, C without H, and hydrated inorganic
     carbonates/minerals having NO C-H (<1.35 A) and NO C-C (<1.70 A) bonds).
  3. Physical geometry filter (is_ordered, valid real elements, min interatomic
     distance >= 0.5 A, atoms <= 500, vol < 100000).
  4. Exact OpenAlphaDiffract filter (12-grid SpacegroupAnalyzer stability, Niggli
     reduction, reduced-cell symmetry consistency rtol=1e-3, comment SG tag).
"""
import argparse
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
from pymatgen.core import Structure, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import downloader as orig_dl

warnings.filterwarnings("ignore")

_G_OUT_DIR = None
_G_FILTERS = None
_G_SYMPREC = 0.01
_G_ANGLE_TOL = 5.0
_G_SKIP_EXISTING = True


def _init_worker(out_dir, filters, symprec, angle_tol, skip_existing):
    global _G_OUT_DIR, _G_FILTERS, _G_SYMPREC, _G_ANGLE_TOL, _G_SKIP_EXISTING
    _G_OUT_DIR = Path(out_dir)
    _G_FILTERS = filters
    _G_SYMPREC = symprec
    _G_ANGLE_TOL = angle_tol
    _G_SKIP_EXISTING = skip_existing


_FORMULA_ELEM_RE = re.compile(r"([A-Z][a-z]?)")


def _quick_formula_organic_reject(formula, mineral):
    """Fast pre-filter before expensive CIF parsing.
    Reject obvious large organic molecules (contains C and H and not a named mineral,
    and either > 2 C atoms with H present in typical organic stoichiometry).
    Hydrated carbonates / named minerals pass through to exact bond-distance check.
    """
    if not formula or not isinstance(formula, str):
        return False
    elems = set(_FORMULA_ELEM_RE.findall(formula))
    if "C" not in elems or "H" not in elems:
        return False
    if mineral and isinstance(mineral, str) and mineral.strip():
        return False
    # Check carbon count in formula (e.g. C16 H11 ...): if C count >= 4 and H present, overwhelmingly organic/MOF
    m_c = re.search(r"\bC(\d+)\b", formula)
    if m_c and int(m_c.group(1)) >= 4:
        return True
    return False


def _is_inorganic_structure(struct: Structure) -> bool:
    """Chemically exact inorganic check on parsed pymatgen Structure.
    - No C -> inorganic
    - C without H -> inorganic (carbides, carbonates, carbon allotropes, cyanides)
    - C with H -> inorganic ONLY if there are NO C-H bonds (<1.35 A) and NO C-C bonds (<1.70 A)
      (retains hydrated carbonates/minerals like malachite, azurite, trona; drops all organics/MOFs).
    """
    elem_set = {sp.symbol for sp in struct.composition.elements}
    if "C" not in elem_set or "H" not in elem_set:
        return True
    # Find C sites and check neighbors within 1.75 A
    c_indices = [i for i, site in enumerate(struct.sites) if site.specie.symbol == "C"]
    if not c_indices:
        return True
    for idx in c_indices:
        neighbors = struct.get_neighbors(struct[idx], r=1.75)
        for nb in neighbors:
            sym = nb.specie.symbol
            dist = nb.nn_distance
            if sym == "H" and dist < 1.35:
                return False
            if sym == "C" and dist < 1.70:
                return False
    return True


def _process_cod_row(item):
    cod_id, cif_text = item
    out_path = _G_OUT_DIR / f"cod_{cod_id}.cif"
    if _G_SKIP_EXISTING and out_path.exists():
        return "skipped"
    if not cif_text or not isinstance(cif_text, str):
        return "no_cif"
    try:
        struct = Structure.from_str(cif_text, fmt="cif")
    except Exception:
        return "parse_err"

    try:
        # Stage 3a: ordered & valid elements & basic size
        if not struct.is_ordered:
            return "disordered"
        if len(struct) == 0 or len(struct) > 500:
            return "too_large"
        if struct.volume <= 0 or struct.volume >= 100000:
            return "vol_out"
        # Check real elements only (no DummySpecies / D)
        for sp in struct.composition.elements:
            if not isinstance(sp, Element):
                return "bad_elem"

        # Stage 2 (exact): inorganic bond check
        if not _is_inorganic_structure(struct):
            return "organic"

        # Stage 3b: minimum interatomic distance check (>= 0.5 A)
        if len(struct) > 1:
            dmat = struct.distance_matrix
            np.fill_diagonal(dmat, np.inf)
            if float(np.min(dmat)) < 0.5:
                return "collision"

        # Stage 4: exact OpenAlphaDiffract SpacegroupAnalyzer stability + Niggli check
        symprecs_list = _G_FILTERS.get("symprecs") or [0.01, 0.05, 0.1]
        angle_tols_list = _G_FILTERS.get("angle_tolerances") or [0.1, 1.0, 2.5, 5.0]
        grid = orig_dl.compute_spacegroup_grid(struct, symprecs_list, angle_tols_list)
        flat = [x for row in grid for x in row if isinstance(x, int)]
        if not flat or flat[0] <= 0 or len(set(flat)) != 1:
            return "sg_unstable"

        std_struct = orig_dl.niggli_reduce(
            struct, symprec=_G_SYMPREC, angle_tolerance=_G_ANGLE_TOL
        )
        sga_conv = SpacegroupAnalyzer(
            struct, symprec=_G_SYMPREC, angle_tolerance=_G_ANGLE_TOL
        )
        sg_num = sga_conv.get_space_group_number()
        if not sg_num or sg_num <= 0:
            return "sg_fail"

        if not orig_dl.check_reduced_cell_consistency(
            struct,
            sg_num,
            symprec=_G_SYMPREC,
            angle_tolerance=_G_ANGLE_TOL,
            rtol=float(_G_FILTERS.get("rtol", 1e-3)),
            vmax=_G_FILTERS.get("max_volume", 100000),
        ):
            return "niggli_inconsistent"

        if not orig_dl.passes_filters(std_struct, _G_FILTERS):
            return "base_filter"

        orig_dl._write_cif_from_struct(
            std_struct,
            out_path,
            sg_num=sg_num,
            sg_symbol=sga_conv.get_space_group_symbol(),
        )
        return "kept"
    except Exception:
        return "proc_err"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True, help="Path to cod_full.parquet")
    p.add_argument("--output-dir", required=True, help="Output dir for cleaned cod_*.cif")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--max-rall", type=float, default=0.15)
    p.add_argument("--exclude-amcsd", action="store_true", help="Exclude 9xxxxxx AMCSD entries")
    p.add_argument("--limit", type=int, default=0, help="Stop after keeping N structures (0=all)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = {
        "max_atoms": 500,
        "max_volume": 100000,
        "require_spacegroup_stability": True,
        "symprecs": [0.01, 0.05, 0.1],
        "angle_tolerances": [0.1, 1.0, 2.5, 5.0],
        "check_reduced_cell_consistency": True,
        "rtol": 1e-3,
    }

    pf = pq.ParquetFile(args.parquet)
    print(f"[COD] Opened {args.parquet}: {pf.metadata.num_rows} rows, {pf.num_row_groups} row groups", flush=True)

    cols = ["file", "vol", "sgNumber", "formula", "mineral", "method", "Rall", "duplicateof", "status", "flags", "cif_text"]
    avail = set(pf.schema_arrow.names)
    read_cols = [c for c in cols if c in avail]

    stats = {
        "total_rows": 0,
        "meta_pass": 0,
        "kept": 0,
        "skipped": 0,
        "no_cif": 0,
        "parse_err": 0,
        "disordered": 0,
        "too_large": 0,
        "vol_out": 0,
        "bad_elem": 0,
        "organic": 0,
        "collision": 0,
        "sg_unstable": 0,
        "sg_fail": 0,
        "niggli_inconsistent": 0,
        "base_filter": 0,
        "proc_err": 0,
    }

    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(out_dir), filters, 0.01, 5.0, True),
    ) as ex:
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=read_cols)
            df = tbl.to_pandas()
            stats["total_rows"] += len(df)

            # Stage 1: Metadata filter
            candidates = []
            for row in df.itertuples(index=False):
                cod_id = getattr(row, "file", None)
                if cod_id is None:
                    continue
                if args.exclude_amcsd and int(cod_id) >= 9000000:
                    continue
                dup = getattr(row, "duplicateof", None)
                if dup is not None and not (isinstance(dup, float) and np.isnan(dup)):
                    continue
                vol = getattr(row, "vol", None)
                if vol is None or (isinstance(vol, float) and (np.isnan(vol) or vol <= 0 or vol >= 100000)):
                    continue
                method = getattr(row, "method", None)
                if isinstance(method, str) and method.strip().lower() == "theoretical":
                    continue
                status = getattr(row, "status", None)
                if isinstance(status, str):
                    sl = status.lower()
                    if any(bad in sl for bad in ("retract", "error", "warning")):
                        continue
                flags = getattr(row, "flags", None)
                if isinstance(flags, str):
                    fl = flags.lower()
                    if "has coordinates" not in fl or "has disorder" in fl:
                        continue
                rall = getattr(row, "Rall", None)
                if rall is not None and not (isinstance(rall, float) and np.isnan(rall)):
                    if float(rall) > args.max_rall:
                        continue
                formula = getattr(row, "formula", None)
                mineral = getattr(row, "mineral", None)
                if _quick_formula_organic_reject(formula, mineral):
                    continue
                cif_text = getattr(row, "cif_text", None)
                candidates.append((int(cod_id), cif_text))

            stats["meta_pass"] += len(candidates)
            if not candidates:
                continue

            for res in ex.map(_process_cod_row, candidates, chunksize=32):
                stats[res] += 1

            print(
                f"[COD] RG {rg+1}/{pf.num_row_groups} | rows={stats['total_rows']} meta_pass={stats['meta_pass']} "
                f"kept={stats['kept']} skipped={stats['skipped']} organic={stats['organic']} "
                f"disordered={stats['disordered']} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
            if args.limit > 0 and (stats["kept"] + stats["skipped"]) >= args.limit:
                break

    print(f"[COD] FINAL STATS ({time.time()-t0:.1f}s): {stats}", flush=True)


if __name__ == "__main__":
    main()
