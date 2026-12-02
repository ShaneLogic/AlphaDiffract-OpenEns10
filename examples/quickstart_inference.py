#!/usr/bin/env python3
"""
Quickstart example: run 10-model AlphaDiffract ensemble inference on the
5 real experimental mineral PXRD spectra included in `examples/sample_spectra/`.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alphadiffract import AlphaDiffractEnsemble


def main():
    ens = AlphaDiffractEnsemble.from_dir(ROOT / "models", device="auto")
    print(f"Loaded {ens.num_models}-model AlphaDiffract ensemble on {ens.device}\n")

    sample_dir = ROOT / "examples" / "sample_spectra"
    for spec_file in sorted(sample_dir.glob("*.txt")):
        res = ens.predict_file(spec_file, top_k=3)
        lp = res["lattice_refined_niggli"]
        print(f"Sample : {spec_file.name}")
        print(f"  Crystal System : {res['crystal_system']} (conf {res['crystal_system_confidence']*100:.1f}%)")
        print(f"  Space Group    : #{res['space_group_number']} {res['space_group_symbol']} (conf {res['space_group_confidence']*100:.1f}%)")
        print(
            "  Top-3 SG       : "
            + ", ".join(
                f"#{c['space_group_number']} {c['space_group_symbol']} ({c['probability']*100:.1f}%)"
                for c in res["space_group_topk"]
            )
        )
        print(
            f"  Lattice (Niggli): a={lp['a_A']:.2f} A, b={lp['b_A']:.2f} A, c={lp['c_A']:.2f} A, "
            f"alpha={lp['alpha_deg']:.1f} deg, beta={lp['beta_deg']:.1f} deg, gamma={lp['gamma_deg']:.1f} deg\n"
        )


if __name__ == "__main__":
    main()
