#!/usr/bin/env python3
"""
Command-line interface for running 10-model AlphaDiffract ensemble inference
on experimental or simulated PXRD patterns (.xy, .txt, .csv, .npy, or a directory).

Example:
  python -m alphadiffract.cli examples/sample_spectra/Quartz_R040031.txt --wavelength 1.541838
  python -m alphadiffract.cli examples/sample_spectra/ --output predictions.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

from .ensemble import AlphaDiffractEnsemble
from .preprocess import COMMON_WAVELENGTHS_A


def _resolve_wavelength(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    if val in COMMON_WAVELENGTHS_A:
        return COMMON_WAVELENGTHS_A[val]
    return float(val)


def _collect_inputs(inputs: List[str]) -> List[Path]:
    files: List[Path] = []
    exts = {".xy", ".txt", ".csv", ".dat", ".npy"}
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {p}")
    return files


def main():
    default_models_dir = Path(__file__).resolve().parent.parent / "models"
    parser = argparse.ArgumentParser(
        description="Run AlphaDiffract 10-model deep ensemble inference on PXRD spectra."
    )
    parser.add_argument("inputs", nargs="+", help="One or more PXRD files (.xy/.txt/.csv/.npy) or directories.")
    parser.add_argument("--models-dir", default=str(default_models_dir), help="Directory containing member_00..09.pt.")
    parser.add_argument("--n-models", type=int, default=10, help="Number of ensemble members to use (1..10).")
    parser.add_argument(
        "--wavelength",
        default=None,
        help="X-ray wavelength in Angstrom (e.g. 1.5406, 1.541838, 0.71073, 0.61992) or alias (CuKa, MoKa, CoKa, 20keV). "
             "Auto-detected from header if omitted (defaults to CuKa 1.541838 A).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of top space-group candidates to show.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Inference device.")
    parser.add_argument("--no-refine", action="store_true", help="Disable crystal-system symmetry constraints on lattice parameters.")
    parser.add_argument("--output", default="", help="Optional path to save predictions (.json or .csv).")
    args = parser.parse_args()

    files = _collect_inputs(args.inputs)
    if not files:
        raise SystemExit("No supported PXRD files found.")

    wl = _resolve_wavelength(args.wavelength)
    ens = AlphaDiffractEnsemble.from_dir(args.models_dir, n_models=args.n_models, device=args.device)
    print(f"[AlphaDiffract] Loaded {ens.num_models} ensemble models on device={ens.device}")

    results = []
    for f in files:
        r = ens.predict_file(
            f,
            wavelength_a=wl,
            top_k=args.top_k,
            apply_symmetry_refinement=not args.no_refine,
        )
        results.append(r)
        lp = r["lattice_refined_niggli"]
        top3_str = ", ".join(
            f"#{c['space_group_number']} {c['space_group_symbol']} ({c['probability']*100:.1f}%)"
            for c in r["space_group_topk"][:3]
        )
        print(
            f"- {f.name}: CS={r['crystal_system']} ({r['crystal_system_confidence']*100:.1f}%) | "
            f"SG=#{r['space_group_number']} {r['space_group_symbol']} ({r['space_group_confidence']*100:.1f}%) | "
            f"Niggli=[{lp['a_A']:.2f}, {lp['b_A']:.2f}, {lp['c_A']:.2f} A; {lp['alpha_deg']:.1f}, {lp['beta_deg']:.1f}, {lp['gamma_deg']:.1f} deg]"
        )
        print(f"    Top-3 SG: {top3_str}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".csv":
            fieldnames = [
                "file", "crystal_system", "crystal_system_confidence",
                "space_group_number", "space_group_symbol", "space_group_confidence",
                "a_A", "b_A", "c_A", "alpha_deg", "beta_deg", "gamma_deg", "top3_space_groups",
            ]
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                for r in results:
                    lp = r["lattice_refined_niggli"]
                    w.writerow({
                        "file": r["file"],
                        "crystal_system": r["crystal_system"],
                        "crystal_system_confidence": r["crystal_system_confidence"],
                        "space_group_number": r["space_group_number"],
                        "space_group_symbol": r["space_group_symbol"],
                        "space_group_confidence": r["space_group_confidence"],
                        **lp,
                        "top3_space_groups": "; ".join(
                            f"#{c['space_group_number']}:{c['space_group_symbol']}({c['probability']:.3f})"
                            for c in r["space_group_topk"][:3]
                        ),
                    })
        else:
            out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"[AlphaDiffract] Saved {len(results)} predictions to {out}")


if __name__ == "__main__":
    main()
