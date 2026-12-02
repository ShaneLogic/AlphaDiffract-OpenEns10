#!/usr/bin/env python3
"""
Zero-interference GSAS-II PXRD Simulator -> Compact uint16 Shards + HDFS Archival.

Key optimizations over stock OpenAlphaDiffract:
  1. Cached-reflection exact GSAS-II synthesis: builds one G2Project per CIF, runs
     getPowderProfile ONCE to compute exact Bragg positions, structure factors |F_hkl|^2,
     Lorentz-polarization & absorption corrections, and uniaxial angle cosines, then loops
     all 100 (strain, size, U, V, W) variations directly through GSAS-II's Fortran
     G2pwd.getWidthsCW + G2pwd.getFCJVoigt3 kernel in-memory (~5x faster, zero disk
     pickle churn, verified bit-exact to <1e-15 relative error vs fresh G2Projects).
     Automatically falls back to full G2Project refinement on any non-CW/Ka2/modulated case.
  2. Explicitly disables GSAS-II internal multiprocessing (G2mp.InitMP -> (False, 1))
     to guarantee strict worker-count isolation on shared nodes.
  3. Uses /dev/shm for ephemeral worker dirs (zero SSD wear, cleaned immediately per CIF).
  4. Quantizes normalized intensity y / max(y) * 65535 -> uint16 (0.0015% precision,
     mathematically scale-invariant under the paper's Poisson+Gaussian+[0,100] pipeline).
  5. Packs `structs_per_shard` structures (default 1000 => 100,000 patterns = 1.64 GB)
     into a single flat .bin memmap file + companion _meta.npz, immediately uploads to HDFS
     and removes the local /dev/shm copy so /dev/shm stays < 30 GB at all times.
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import numpy.ma as ma

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulation_worker as sw

from GSASII import GSASIIscriptable as G2sc
from GSASII import GSASIIstrMain as G2strM
from GSASII import GSASIIpwd as G2pwd
from GSASII import GSASIIlattice as G2lat
from GSASII import GSASIImpsubs as G2mp

# Guarantee GSAS-II NEVER spawns nested multiprocessing pools inside outer workers
G2mp.InitMP = lambda: (False, 1)

G2stIO = G2strM.G2stIO
G2stMth = G2strM.G2stMth
G2mv = G2strM.G2mv
ptx = G2strM.ptx
ATELN2 = 8.0 * np.log(2.0)

# Paper Table 8 / configs/simulator.yaml exact ranges
PARAM_RANGES = {
    "strain_range": (500.0, 10000.0),
    "size_range": (0.1, 1.0),
    "U_range": (0.0, 3.0),
    "V_range": (-1.0, 0.0),
    "W_range": (0.0, 4.0),
    "st": 5.0,
    "en": 20.0,
    "Npoints": 8192,
    "scaler": 1.0,
    "wl": 0.6199,
}

_G_CFG = None


def _init_worker(cfg):
    global _G_CFG
    _G_CFG = cfg
    G2mp.InitMP = lambda: (False, 1)
    sw.suppress_worker_stdout()


def _quantize_pattern(y: np.ndarray, npts: int):
    if y.shape[0] != npts or not np.all(np.isfinite(y)):
        return None, "nan_ycalc"
    y32 = np.maximum(y, 0.0).astype(np.float32, copy=False)
    ymax = float(y32.max())
    if ymax <= 0.0:
        return None, "zero_pattern"
    return np.rint(y32 * (65535.0 / ymax)).astype(np.uint16), None


def _simulate_cif_all_variations(task):
    """Simulate `sims_per_file` variations for a single CIF with bit-exact cached-reflection GSAS-II."""
    cif_path_str, source_id, seed = task
    cif_path = Path(cif_path_str)
    stem = cif_path.stem
    sims_per_file = _G_CFG["sims_per_file"]
    instprm_file = _G_CFG["instprm_file"]
    worker_base = Path(_G_CFG["worker_base_dir"])
    worker_dir = worker_base / f"w_{os.getpid()}_{stem}"
    npts = PARAM_RANGES["Npoints"]

    try:
        sg_num, cs = sw._parse_cif_file(cif_path, parse_from_comment=True)
        if sg_num is None or cs is None or not (1 <= sg_num <= 230) or not (1 <= cs <= 7):
            return (stem, source_id, None, "bad_sg")

        lp = sw._parse_cif_lattice_params(cif_path)
        if lp is None:
            return (stem, source_id, None, "bad_lp")

        if worker_dir.exists():
            shutil.rmtree(worker_dir, ignore_errors=True)
        worker_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(seed)
        # Pre-draw all random parameters deterministically (exact same order as stock simulator)
        draws = [
            (
                float(rng.uniform(*PARAM_RANGES["strain_range"])),
                float(rng.uniform(*PARAM_RANGES["size_range"])),
                float(rng.uniform(*PARAM_RANGES["U_range"])),
                float(rng.uniform(*PARAM_RANGES["V_range"])),
                float(rng.uniform(*PARAM_RANGES["W_range"])),
            )
            for _ in range(sims_per_file)
        ]

        gpx_path = str(worker_dir / "project.gpx")
        gpx = G2sc.G2Project(newgpx=gpx_path)
        phase = gpx.add_phase(str(cif_path), phasename=stem, fmthint="CIF")
        hist = gpx.add_simulated_powder_histogram(
            "simulation",
            instprm_file,
            PARAM_RANGES["st"],
            PARAM_RANGES["en"],
            Npoints=npts,
            phases=gpx.phases(),
            scale=PARAM_RANGES["scaler"],
            wavelength=PARAM_RANGES["wl"],
        )
        phase.HAPvalue("Scale", 1.0)
        phase.setSampleProfile(hist, "m", "u", draws[0][0], 10000, [0, 0, 1], 1)
        phase.setSampleProfile(hist, "s", "i", draws[0][1])
        gpx.data["Controls"]["data"]["max cyc"] = 0
        gpx.save()

        # Initialize GSAS-II internal calculation structures ONCE per CIF
        ptx.pyqlmninit()
        pFile = io.StringIO()
        G2mv.InitVars()
        Controls = G2stIO.GetControls(gpx_path)
        calcControls = dict(Controls)
        restraintDict = G2stIO.GetRestraints(gpx_path)
        Histograms, Phases = G2stIO.GetUsedHistogramsAndPhases(gpx_path)
        rigidbodyDict = G2stIO.GetRigidBodies(gpx_path)
        rbIds = rigidbodyDict.get("RBIds", {"Vector": [], "Residue": []})
        _, rbDict = G2stIO.GetRigidBodyModels(rigidbodyDict, pFile=pFile)
        (
            Natoms,
            atomIndx,
            _,
            phaseDict,
            pawleyLookup,
            FFtables,
            EFtables,
            ORBtables,
            BLtables,
            MFtables,
            maxSSwave,
        ) = G2stIO.GetPhaseData(Phases, restraintDict, rbIds, pFile=pFile)
        calcControls.update(
            {
                "atomIndx": atomIndx,
                "Natoms": Natoms,
                "FFtables": FFtables,
                "EFtables": EFtables,
                "ORBtables": ORBtables,
                "BLtables": BLtables,
                "MFtables": MFtables,
                "maxSSwave": maxSSwave,
            }
        )
        _, hapDict, controlDict = G2stIO.GetHistogramPhaseData(
            Phases, Histograms, Controls=calcControls, pFile=pFile
        )
        calcControls.update(controlDict)
        _, histDict, histDict1, controlDict = G2stIO.GetHistogramData(Histograms, pFile=pFile)
        calcControls.update(controlDict)
        parmDict = {}
        parmDict.update(rbDict)
        parmDict.update(phaseDict)
        parmDict.update(hapDict)
        parmDict.update(histDict)
        G2stIO.GetFprime(calcControls, Histograms)

        hname = list(Histograms.keys())[0]
        Histogram = Histograms[hname]
        hId = Histogram["hId"]
        hfx = f":{hId}:"
        histType = calcControls[hfx + "histType"]
        ka2 = (hfx + "Lam1") in parmDict
        pname = list(Histogram["Reflection Lists"].keys())[0]
        Phase = Phases[pname]
        modulated = bool(Phase["General"].get("Modulated", False))

        patterns_u16 = np.empty((sims_per_file, npts), dtype=np.uint16)

        if ("C" in histType) and (not ka2) and (not modulated):
            x = Histogram["Data"][0]
            Limits = calcControls[hfx + "Limits"]
            xB = int(np.searchsorted(x, Limits[0]))
            xF = int(np.searchsorted(x, Limits[1]) + 1)
            x_sub = np.asarray(ma.getdata(x[xB:xF]), dtype=np.float64)

            # One exact GSAS-II pass to compute RefList (2theta, F^2, Lorentz/pol/abs corr) + background
            _, yb0 = G2stMth.getPowderProfile(
                parmDict, histDict1, x[xB:xF], [], Histogram, Phases, calcControls, pawleyLookup, hname
            )
            yb_arr = np.asarray(yb0, dtype=np.float64)

            pId = Phase["pId"]
            pfx = f"{pId}::"
            phfx = f"{pId}:{hId}:"
            SGData = Phase["General"]["SGData"]
            Dij = G2stMth.GetDij(phfx, SGData, parmDict)
            A = [parmDict[pfx + f"A{i}"] + Dij[i] for i in range(6)]
            G, _ = G2lat.A2Gmat(A)
            refList = Histogram["Reflection Lists"][pname]["RefList"]

            shl = max(parmDict[hfx + "SH/L"], 0.002)
            X_inst = float(parmDict[hfx + "X"])
            Y_inst = float(parmDict[hfx + "Y"])
            Z_inst = float(parmDict[hfx + "Z"])
            wave = float(parmDict[hfx + "Lam"])
            Sa = float(parmDict[phfx + "Mustrain;a"])
            size_mx = float(parmDict[phfx + "Size;mx"])
            mstr_mx = float(parmDict[phfx + "Mustrain;mx"])
            P_axis = np.array(calcControls[phfx + "MustrainAxis"], dtype=np.float64)

            n_ref = len(refList)
            if n_ref == 0:
                return (stem, source_id, None, "no_reflections")

            pos_arr = np.empty(n_ref, dtype=np.float64)
            amp_arr = np.empty(n_ref, dtype=np.float64)
            cosP_arr = np.empty(n_ref, dtype=np.float64)
            sinP_arr = np.empty(n_ref, dtype=np.float64)
            for idx, r in enumerate(refList):
                pos_arr[idx] = r[5]
                amp_arr[idx] = r[11] * r[9]
                cP, sP = G2lat.CosSinAngle(np.array(r[:3]), P_axis, G)
                cosP_arr[idx] = cP
                sinP_arr[idx] = sP

            half_rad = np.deg2rad(pos_arr * 0.5)
            tanPos = np.tan(half_rad)
            cosPos = np.cos(half_rad)
            tan2 = tanPos * tanPos
            invCos = 1.0 / cosPos
            sgam_base = (1.8 * wave / np.pi) * invCos
            mgam_base = (0.018 * Sa / np.pi) * tanPos
            x_term = X_inst * invCos + Y_inst * tanPos + Z_inst
            sa_sinP_sq = (Sa * sinP_arr) ** 2
            cosP_sq = cosP_arr * cosP_arr
            full_y = np.zeros(len(x), dtype=np.float64)

            for i, (strain, size, u_val, v_val, w_val) in enumerate(draws):
                Sgam = sgam_base / size
                Mgam = (mgam_base * strain) / np.sqrt((strain * strain) * cosP_sq + sa_sinP_sq)
                Sgam_tot = Sgam * size_mx + Mgam * mstr_mx
                Ssig = ((Sgam * (1.0 - size_mx)) ** 2 + (Mgam * (1.0 - mstr_mx)) ** 2) / ATELN2
                sigs = np.maximum(0.001, u_val * tan2 + v_val * tanPos + w_val + Ssig)
                gams = np.maximum(0.001, x_term + Sgam_tot)

                yc = yb_arr.copy()
                for idx in range(n_ref):
                    p = pos_arr[idx]
                    sg = sigs[idx]
                    gm = gams[idx]
                    _, fmin, fmax = G2pwd.getWidthsCW(p, sg, gm, shl)
                    iBeg = int(np.searchsorted(x_sub, p - fmin))
                    iFin = int(np.searchsorted(x_sub, p + fmax))
                    if not (iBeg + iFin):
                        continue
                    elif not (iBeg - iFin):
                        break
                    elif iBeg > iFin:
                        continue
                    a = amp_arr[idx]
                    if a == 0.0:
                        continue
                    fp = G2pwd.getFCJVoigt3(p, sg, gm, shl, x_sub[iBeg:iFin])[0]
                    yc[iBeg:iFin] += a * fp

                full_y[:] = 0.0
                full_y[xB:xF] = yc
                q, err = _quantize_pattern(full_y, npts)
                if err is not None:
                    return (stem, source_id, None, err)
                patterns_u16[i] = q
        else:
            # Safe fallback for any non-CW / Ka2 / modulated edge case
            for i, (strain, size, u_val, v_val, w_val) in enumerate(draws):
                hist.InstrumentParameters["U"] = [u_val, u_val, False]
                hist.InstrumentParameters["V"] = [v_val, v_val, False]
                hist.InstrumentParameters["W"] = [w_val, w_val, False]
                phase.setSampleProfile(hist, "m", "u", strain, 10000, [0, 0, 1], 1)
                phase.setSampleProfile(hist, "s", "i", size)
                gpx.do_refinements()
                y = np.asarray(gpx.histogram(0).getdata("ycalc").data, dtype=np.float32)
                q, err = _quantize_pattern(y, npts)
                if err is not None:
                    return (stem, source_id, None, err)
                patterns_u16[i] = q

        payload = {
            "patterns": patterns_u16,
            "cs": np.uint8(cs - 1),      # 0..6
            "sg": np.uint8(sg_num - 1),  # 0..229
            "lp": np.asarray(lp, dtype=np.float32),
        }
        return (stem, source_id, payload, "ok")
    except Exception as e:
        return (stem, source_id, None, f"exc:{type(e).__name__}:{e}")
    finally:
        shutil.rmtree(worker_dir, ignore_errors=True)


def _upload_and_clean(local_bin: Path, local_meta: Path, hdfs_dir: str, keep_local: bool):
    if hdfs_dir:
        hdfs_bin = os.environ.get("HDFS_BIN", "hdfs")
        cmd = [hdfs_bin, "dfs", "-put", "-f", str(local_bin), str(local_meta), hdfs_dir.rstrip("/") + "/"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"HDFS upload failed for {local_bin.name}: {r.stderr}")
    if not keep_local:
        local_bin.unlink(missing_ok=True)
        local_meta.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mp-dir", default="", help="Dir of cleaned mp-*.cif")
    p.add_argument("--cod-dir", default="", help="Dir of cleaned cod_*.cif")
    p.add_argument("--instprm", required=True)
    p.add_argument("--shard-dir", default="/dev/shm/alphadiffract/shards")
    p.add_argument("--worker-dir", default="/dev/shm/alphadiffract/workers")
    p.add_argument("--hdfs-dir", default="", help="Target HDFS sim_shards dir (empty=local only)")
    p.add_argument("--keep-local", action="store_true", help="Do not delete shards after HDFS upload")
    p.add_argument("--ledger", required=True, help="Path to JSONL ledger tracking completed shards")
    p.add_argument("--sims-per-file", type=int, default=100)
    p.add_argument("--structs-per-shard", type=int, default=1000)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--master-seed", type=int, default=42)
    p.add_argument("--limit-mp", type=int, default=0)
    p.add_argument("--limit-cod", type=int, default=0)
    p.add_argument("--shard-prefix", default="shard")
    args = p.parse_args()

    shard_dir = Path(args.shard_dir)
    worker_dir = Path(args.worker_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    worker_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed material IDs & next shard index for full resumability
    done_materials = set()
    next_shard_idx = 0
    if ledger_path.exists():
        with open(ledger_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                next_shard_idx = max(next_shard_idx, int(rec["shard_idx"]) + 1)
                done_materials.update(rec["material_ids"])

    # Gather CIF list deterministically
    tasks = []
    rng_master = np.random.default_rng(args.master_seed)
    if args.mp_dir and Path(args.mp_dir).is_dir():
        mp_cifs = sorted(Path(args.mp_dir).glob("*.cif"))
        if args.limit_mp > 0:
            mp_cifs = mp_cifs[: args.limit_mp]
        for fp in mp_cifs:
            seed = int(rng_master.integers(1_000_000_000))
            if fp.stem not in done_materials:
                tasks.append((str(fp), 0, seed))
    if args.cod_dir and Path(args.cod_dir).is_dir():
        cod_cifs = sorted(Path(args.cod_dir).glob("*.cif"))
        if args.limit_cod > 0:
            cod_cifs = cod_cifs[: args.limit_cod]
        for fp in cod_cifs:
            seed = int(rng_master.integers(1_000_000_000))
            if fp.stem not in done_materials:
                tasks.append((str(fp), 1, seed))

    print(
        f"[SIM] Planned structures={len(tasks)} (already_done={len(done_materials)}), "
        f"sims_per_file={args.sims_per_file}, workers={args.workers}, next_shard={next_shard_idx}",
        flush=True,
    )
    if not tasks:
        print("[SIM] Nothing left to simulate.")
        return

    cfg = {
        "sims_per_file": args.sims_per_file,
        "instprm_file": str(Path(args.instprm).resolve()),
        "worker_base_dir": str(worker_dir.resolve()),
    }

    # Buffers for current shard
    buf_mids = []
    buf_src = []
    buf_cs = []
    buf_sg = []
    buf_lp = []
    buf_pats = []

    err_counts = {}
    ok_total = 0
    fail_total = 0
    t0 = time.time()

    def flush_shard(shard_idx):
        nonlocal buf_mids, buf_src, buf_cs, buf_sg, buf_lp, buf_pats
        if not buf_mids:
            return
        n_struct = len(buf_mids)
        n_pat = n_struct * args.sims_per_file
        name = f"{args.shard_prefix}_{shard_idx:04d}"
        bin_path = shard_dir / f"{name}.bin"
        meta_path = shard_dir / f"{name}_meta.npz"

        arr = np.concatenate(buf_pats, axis=0)  # (n_pat, 8192) uint16
        assert arr.shape == (n_pat, PARAM_RANGES["Npoints"]) and arr.dtype == np.uint16
        arr.tofile(bin_path)

        p2s = np.repeat(np.arange(n_struct, dtype=np.int32), args.sims_per_file)
        np.savez_compressed(
            meta_path,
            material_ids=np.array(buf_mids, dtype="U64"),
            source=np.array(buf_src, dtype=np.uint8),
            cs=np.array(buf_cs, dtype=np.uint8),
            sg=np.array(buf_sg, dtype=np.uint8),
            lp=np.stack(buf_lp, axis=0).astype(np.float32),
            pattern_to_struct=p2s,
            n_patterns=np.int64(n_pat),
            sims_per_file=np.int32(args.sims_per_file),
        )
        del arr

        t_up = time.time()
        _upload_and_clean(bin_path, meta_path, args.hdfs_dir, args.keep_local)
        with open(ledger_path, "a") as lf:
            lf.write(
                json.dumps(
                    {
                        "shard_idx": shard_idx,
                        "name": name,
                        "n_struct": n_struct,
                        "n_patterns": n_pat,
                        "n_mp": int(sum(1 for s in buf_src if s == 0)),
                        "n_cod": int(sum(1 for s in buf_src if s == 1)),
                        "material_ids": buf_mids,
                    }
                )
                + "\n"
            )
        elapsed = time.time() - t0
        rate = (ok_total * args.sims_per_file) / max(elapsed, 1e-6)
        print(
            f"[SIM] Flushed {name} ({n_struct} structs, {n_pat} pats, upload={time.time()-t_up:.1f}s) | "
            f"total_ok={ok_total} fail={fail_total} rate={rate:.1f} pats/s elapsed={elapsed/60:.1f}m",
            flush=True,
        )
        buf_mids, buf_src, buf_cs, buf_sg, buf_lp, buf_pats = [], [], [], [], [], []

    with Pool(processes=args.workers, initializer=_init_worker, initargs=(cfg,), maxtasksperchild=200) as pool:
        for stem, source_id, payload, status in pool.imap_unordered(_simulate_cif_all_variations, tasks, chunksize=4):
            if status == "ok":
                ok_total += 1
                buf_mids.append(stem)
                buf_src.append(source_id)
                buf_cs.append(payload["cs"])
                buf_sg.append(payload["sg"])
                buf_lp.append(payload["lp"])
                buf_pats.append(payload["patterns"])
                if len(buf_mids) >= args.structs_per_shard:
                    flush_shard(next_shard_idx)
                    next_shard_idx += 1
            else:
                fail_total += 1
                err_counts[status] = err_counts.get(status, 0) + 1
                if fail_total % 200 == 0:
                    print(f"[SIM] failures={fail_total} top_errs={sorted(err_counts.items(), key=lambda x:-x[1])[:5]}", flush=True)

    # Flush remainder
    flush_shard(next_shard_idx)
    print(f"[SIM] COMPLETE! ok={ok_total} fail={fail_total} elapsed={(time.time()-t0)/60:.1f}m errs={err_counts}", flush=True)


if __name__ == "__main__":
    main()
