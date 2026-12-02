#!/usr/bin/env python3
"""
Download and preprocess the RRUFF experimental PXRD benchmark directly from RRUFF.
Follows AlphaDiffract paper Methods ("Data curation"):
  1. Download official background-corrected PXRD patterns (XY_Processed.zip) & DIF files (DIF.zip).
  2. Parse DIF cell parameters, space group, and (when complete) atomic positions.
  3. Match PXRD patterns with DIF entries; convert Cu K-alpha (8.04 keV, 1.5406 A) or
     other wavelengths to equivalent 20 keV (0.6199 A) 2theta range [5, 20] deg via Bragg's law.
  4. Interpolate onto 8192 equally spaced points, floor negatives at 0, normalize [0, 100].
  5. Save compact rruff_eval.npz for validation during training & final ensemble evaluation.
"""
import argparse
import math
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulation_worker as sw

TARGET_WL = 0.61992  # 20 keV in Angstrom
THETA_MIN = 5.0
THETA_MAX = 20.0
N_POINTS = 8192


def _download_if_missing(url: str, dst: Path):
    if dst.is_file() and dst.stat().st_size > 10000:
        print(f"[RRUFF] Using cached {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RRUFF] Downloading {url} -> {dst} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    print(f"[RRUFF] Downloaded {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def _extract_rruff_id(filename: str):
    m = re.search(r"(R\d{6})", filename)
    return m.group(1) if m else None


def _parse_dif_bytes(raw_bytes: bytes):
    text = raw_bytes.decode("latin-1", errors="ignore")
    cell = None
    sg_sym = None
    wl = 1.541838  # default Cu K-alpha if unspecified
    atoms = []
    in_atoms = False
    for raw in text.splitlines():
        line = raw.replace("\\par", "").strip()
        if not line:
            if in_atoms:
                in_atoms = False
            continue
        up = line.upper()
        if "CELL PARAMETERS" in up:
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
            if len(nums) >= 6:
                cell = [float(x) for x in nums[:6]]
        elif "SPACE GROUP" in up:
            toks = line.split()
            if toks:
                sg_sym = toks[-1].strip()
        elif "WAVELENGTH" in up:
            nums = re.findall(r"\d+\.\d+", line)
            if nums:
                wl = float(nums[0])
        elif up.startswith("ATOM") and "X" in up and "Y" in up:
            in_atoms = True
            continue
        elif in_atoms:
            parts = line.split()
            if len(parts) >= 5:
                el = re.sub(r"[^A-Za-z]", "", parts[0])
                if el and el not in ("Oh", "Wa", "Ow", "Oa", "Ob", "Oc", "Od", "Sl", "OH", "Oo", "Op", "Ol", "Oe"):
                    try:
                        atoms.append((el, float(parts[1]), float(parts[2]), float(parts[3])))
                    except ValueError:
                        pass

    if cell is None or sg_sym is None:
        return None
    sg_num = sw.get_sg_num_from_symbol(sg_sym)
    if sg_num is None or not (1 <= sg_num <= 230):
        return None
    cs = sw.get_crystal_system(sg_num)
    if cs is None:
        return None

    # Validate lattice volume & Niggli reduced cell if possible
    try:
        lat = Lattice.from_parameters(*cell)
        if lat.volume <= 0 or lat.volume >= 100000:
            return None
        niggli_lat = lat.get_niggli_reduced_lattice()
        lp = np.array(
            [niggli_lat.a, niggli_lat.b, niggli_lat.c, niggli_lat.alpha, niggli_lat.beta, niggli_lat.gamma],
            dtype=np.float32,
        )
    except Exception:
        return None

    return {
        "sg": sg_num - 1,
        "cs": cs - 1,
        "wl": wl,
        "lp": lp,
        "has_atoms": len(atoms) > 0,
    }


def _parse_xy_bytes(raw_bytes: bytes):
    text = raw_bytes.decode("latin-1", errors="ignore")
    wl = 1.541838
    xs, ys = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("##"):
            if "WAVELENGTH" in s.upper() or "X-RAY" in s.upper():
                m = re.search(r"(\d+\.\d+)", s)
                if m:
                    val = float(m.group(1))
                    if 0.1 < val < 3.0:
                        wl = val
            continue
        parts = re.split(r"[,\s]+", s)
        if len(parts) >= 2:
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError:
                continue
    if len(xs) < 100:
        return None
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), wl


def _convert_to_20kev_8192(two_theta_exp: np.ndarray, inten: np.ndarray, wl_exp: float):
    """Map experimental 2theta (at wl_exp) to equivalent 20 keV (0.61992 A) [5, 20] deg, 8192 pts."""
    sin_th_exp = np.sin(np.deg2rad(two_theta_exp * 0.5))
    sin_th_new = sin_th_exp * (TARGET_WL / wl_exp)
    valid = (sin_th_new > 0.0) & (sin_th_new < 1.0)
    if valid.sum() < 100:
        return None
    tt_new = 2.0 * np.rad2deg(np.arcsin(sin_th_new[valid]))
    y_new = inten[valid]
    order = np.argsort(tt_new)
    tt_new = tt_new[order]
    y_new = y_new[order]

    # Require coverage of target [5, 20] deg range (allow tiny 0.2 deg margin at edges)
    if tt_new[0] > THETA_MIN + 0.2 or tt_new[-1] < THETA_MAX - 0.2:
        return None

    grid = np.linspace(THETA_MIN, THETA_MAX, N_POINTS, dtype=np.float64)
    y_interp = np.interp(grid, tt_new, y_new).astype(np.float32)
    np.maximum(y_interp, 0.0, out=y_interp)
    ymin, ymax = float(y_interp.min()), float(y_interp.max())
    if ymax - ymin <= 1e-10:
        return None
    y_interp = (y_interp - ymin) / (ymax - ymin) * 100.0
    return y_interp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/tmp/alphadiffract/rruff_raw")
    p.add_argument("--output-npz", required=True)
    args = p.parse_args()

    wdir = Path(args.work_dir)
    xy_zip = wdir / "XY_Processed.zip"
    dif_zip = wdir / "DIF.zip"

    _download_if_missing("https://www.rruff.net/zipped_data_files/powder/XY_Processed.zip", xy_zip)
    _download_if_missing("https://www.rruff.net/zipped_data_files/powder/DIF.zip", dif_zip)

    # Parse DIF metadata keyed by RRUFF ID (Rxxxxxx)
    dif_map = {}
    with zipfile.ZipFile(dif_zip, "r") as zf:
        for name in zf.namelist():
            rid = _extract_rruff_id(name)
            if not rid or rid in dif_map:
                continue
            parsed = _parse_dif_bytes(zf.read(name))
            if parsed is not None:
                dif_map[rid] = parsed
    print(f"[RRUFF] Parsed {len(dif_map)} valid DIF structures", flush=True)

    xs_out, cs_out, sg_out, lp_out, lp_mask_out, ids_out = [], [], [], [], [], []
    seen = set()
    with zipfile.ZipFile(xy_zip, "r") as zf:
        for name in sorted(zf.namelist()):
            if not (name.lower().endswith(".txt") or name.lower().endswith(".xy")):
                continue
            rid = _extract_rruff_id(name)
            if not rid or rid not in dif_map or rid in seen:
                continue
            xy = _parse_xy_bytes(zf.read(name))
            if xy is None:
                continue
            tt, inten, wl_xy = xy
            info = dif_map[rid]
            wl = wl_xy if (0.2 < wl_xy < 2.5) else info["wl"]
            pat = _convert_to_20kev_8192(tt, inten, wl)
            if pat is None:
                continue
            seen.add(rid)
            xs_out.append(pat)
            cs_out.append(info["cs"])
            sg_out.append(info["sg"])
            lp_out.append(info["lp"])
            lp_mask_out.append(info["has_atoms"])
            ids_out.append(rid)

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x=np.stack(xs_out, axis=0).astype(np.float32),
        cs=np.asarray(cs_out, dtype=np.uint8),
        sg=np.asarray(sg_out, dtype=np.uint8),
        lp=np.stack(lp_out, axis=0).astype(np.float32),
        lp_mask=np.asarray(lp_mask_out, dtype=bool),
        rruff_ids=np.asarray(ids_out, dtype="U16"),
    )
    print(
        f"[RRUFF] Saved {out_path}: N={len(xs_out)} patterns (with atomic coords for LP={sum(lp_mask_out)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
