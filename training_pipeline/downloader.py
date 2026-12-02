# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/blob/main/LICENSE

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List

import yaml
from tqdm import tqdm
from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.io.cif import CifWriter


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def get_api_key() -> str:
    api_key = os.environ.get("MP_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MP_API_KEY not found in environment. Copy .env.example to .env and set MP_API_KEY.")
    return api_key


def _write_cif_from_struct(
    structure: Structure,
    out_path: Path,
    sg_num: Optional[int] = None,
    sg_symbol: Optional[str] = None,
) -> None:
    """
    Write structure to CIF using pymatgen's CifWriter without forcing symmetry detection (emit P1/minimal symmetry).
    Then annotate the file with original space group/crystal system as comment lines so downstream tools ignore them.
    """
    try:
        # Write CIF without forcing symmetry detection (emit P1/minimal symmetry with fully expanded sites)
        CifWriter(structure).write_file(out_path)
    except Exception as e:
        raise RuntimeError(f"Failed to write CIF to {out_path}: {e}")

    # Post-process CIF to add original symmetry as comments (ignored by CIF parsers)
    with open(out_path, "r", errors="ignore") as f:
        lines = f.readlines()

    comment = f"# _original_symmetry_space_group_name_H-M   '{str(sg_symbol)}'\n"

    insert_idx = 1 if len(lines) >= 1 else 0
    lines.insert(insert_idx, comment)

    with open(out_path, "w") as f:
        f.writelines(lines)

def niggli_reduce(
    structure: Structure,
    symprec: float = 0.01,
    angle_tolerance: float = 5.0,
) -> Structure:
    """
    Build the Niggli-reduced structure using pymatgen's canonical workflow:
      1) Convert to conventional standard cell via Structure.to_conventional(...)
      2) Apply Niggli reduction via Structure.get_reduced_structure(reduction_algo='niggli')
    This ensures a proper change-of-basis for atomic coordinates, avoiding lattice-only swaps.
    """
    conventional = structure.to_conventional(symprec=symprec, angle_tolerance=angle_tolerance)
    reduced_structure = conventional.get_reduced_structure(reduction_algo="niggli")
    return reduced_structure


def passes_filters(
    structure: Structure,
    filters: Dict[str, Any],
) -> bool:
    """Apply base filters using structure properties (volume only)."""
    max_atoms: Optional[int] = filters.get("max_atoms")
    min_volume: Optional[float] = filters.get("min_volume")
    max_volume: Optional[float] = filters.get("max_volume")

    # Atom count filter
    atom_count = len(structure)
    if isinstance(max_atoms, int) and atom_count > max_atoms:
        return False

    # Volume filter
    vol = structure.volume
    if isinstance(min_volume, (int, float)) and vol < float(min_volume):
        return False
    if isinstance(max_volume, (int, float)) and vol > float(max_volume):
        return False

    return True


def _get_crystal_system_from_sg(sg_num: Optional[int]) -> Optional[int]:
    """Map space group number to crystal system category (1–7)."""
    if not isinstance(sg_num, int):
        return None
    if sg_num <= 2:
        return 1  # Triclinic
    elif sg_num <= 15:
        return 2  # Monoclinic
    elif sg_num <= 74:
        return 3  # Orthorhombic
    elif sg_num <= 142:
        return 4  # Tetragonal
    elif sg_num <= 167:
        return 5  # Trigonal
    elif sg_num <= 194:
        return 6  # Hexagonal
    elif sg_num <= 230:
        return 7  # Cubic
    return None


def compute_spacegroup_grid(structure: Structure, symprecs: List[float], angle_tolerances: List[float]) -> List[List[int]]:
    """
    Compute space group numbers across a grid of (symprec, angle_tolerance)
    using SpacegroupAnalyzer on the provided structure.
    Returns a 2D list of ints (0 for failures).
    """
    grid: List[List[int]] = []
    for sym in symprecs:
        row: List[int] = []
        for ang in angle_tolerances:
            try:
                sg = SpacegroupAnalyzer(structure, symprec=float(sym), angle_tolerance=float(ang)).get_space_group_number()
                row.append(int(sg))
            except Exception:
                row.append(0)
        grid.append(row)
    return grid


def is_spacegroup_stable(spacegroup_grid: List[List[int]]) -> bool:
    """
    Returns True if all entries in the grid are identical. Zeros (failures) are treated as values.
    """
    flat = [x for row in spacegroup_grid for x in row if isinstance(x, int)]
    if not flat:
        return False
    return len(set(flat)) <= 1


def check_reduced_cell_consistency(structure: Structure, sg_num: int, symprec: float, angle_tolerance: float, rtol: float = 1e-5, vmax: Optional[float] = None) -> bool:
    """
    Check whether the Niggli-reduced cell parameters match the expected crystal system symmetry
    for the provided space group number, using absolute tolerance rtol on lengths and angles.
    Also enforce an optional maximum volume constraint (vmax). The check is performed on the
    Niggli-reduced lattice built from the conventional cell regardless of output representation.
    """
    # Build Niggli-reduced structure from conventional cell
    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec, angle_tolerance=angle_tolerance)
        conv = sga.get_conventional_standard_structure()
        red_lat = conv.lattice.get_niggli_reduced_lattice()
        reduced = Structure(
            lattice=red_lat,
            species=conv.species,
            coords=conv.frac_coords,
            to_unit_cell=True,
        )
        lat = reduced.lattice
        a, b, c = float(lat.a), float(lat.b), float(lat.c)
        alpha, beta, gamma = float(lat.alpha), float(lat.beta), float(lat.gamma)
        vol = float(lat.volume)
    except Exception:
        return False

    if isinstance(vmax, (int, float)) and vol > float(vmax):
        return False

    cs = _get_crystal_system_from_sg(sg_num)
    if cs is None:
        return False

    # Helpers (absolute tolerance)
    def equal(x: float, y: float) -> bool:
        return abs(x - y) < rtol

    def unequal(x: float, y: float) -> bool:
        return not equal(x, y)

    # Category checks
    def is_cubic() -> bool:
        return equal(a, b) and equal(b, c) and equal(alpha, 90.0) and equal(beta, 90.0) and equal(gamma, 90.0)

    def is_hex_trig() -> bool:
        case1 = equal(a, b) and unequal(b, c) and equal(alpha, 90.0) and equal(beta, 90.0) and equal(gamma, 120.0)
        case2 = unequal(a, b) and equal(b, c) and equal(alpha, 120.0) and equal(beta, 90.0) and equal(gamma, 90.0)
        return case1 or case2

    def is_rhombohedral() -> bool:
        return equal(a, b) and equal(b, c) and equal(alpha, beta) and equal(beta, gamma) and unequal(alpha, 90.0)

    def is_tetragonal() -> bool:
        cond_lengths = (equal(a, b) and unequal(b, c)) or (unequal(a, b) and equal(b, c))
        return cond_lengths and equal(alpha, 90.0) and equal(beta, 90.0) and equal(gamma, 90.0)

    def is_orthorhombic() -> bool:
        return unequal(a, b) and unequal(b, c) and equal(alpha, 90.0) and equal(beta, 90.0) and equal(gamma, 90.0)

    def is_monoclinic() -> bool:
        non90 = sum(1 for ang in (alpha, beta, gamma) if unequal(ang, 90.0))
        eq90 = sum(1 for ang in (alpha, beta, gamma) if equal(ang, 90.0))
        return non90 == 1 and eq90 == 2

    # Main logic using original script semantics
    if cs == 7 and is_cubic():
        return True
    if cs in (6, 5) and is_hex_trig():
        return True
    if cs == 4 and is_tetragonal():
        return True
    if cs == 3 and is_orthorhombic():
        return True
    if cs == 2 and is_monoclinic():
        return True
    if cs == 1:
        # Accept triclinic if it does not match any other category (exclude mislabeled rhombohedral)
        return not (is_cubic() or is_hex_trig() or is_rhombohedral() or is_tetragonal() or is_orthorhombic() or is_monoclinic())

    return False


def download_cifs_entire_db(
    api_key: str,
    output_dir: Path,
    dry_run: bool = False,
    filters: Optional[Dict[str, Any]] = None,
    representation: Optional[Dict[str, Any]] = None,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """
    Download CIFs for the entire Materials Project database using mp_api SummaryRester,
    applying initial filters and forcing Niggli-reduced lattice output built from the conventional cell.

    Behavior:
      - Whole-database retrieval via mp_api.
      - Convert structures using Structure.from_dict.
      - Apply base filters: atom count and volume.
      - Force Niggli reduction of the conventional standard structure (configurable symprec/angle_tolerance).
      - Write CIFs named by material_id (no suffix).

    Returns summary counts for requested, downloaded, skipped_existing, filtered_out, errors.
    """
    summary = {"requested": 0, "skipped_existing": 0, "downloaded": 0, "filtered_out": 0, "errors": 0}

    filters = filters or {}
    representation = representation or {}
    symprec = float(representation.get("symprec") or 0.01)
    angle_tolerance = float(representation.get("angle_tolerance") or 5.0)

    with MPRester(api_key, monty_decode=False, use_document_model=False) as mpr:
        if dry_run:
            try:
                total = mpr.materials.summary.count({"deprecated": False})
                summary["requested"] = total
                print(
                    f"[DRY-RUN] Would download and filter the entire materials summary dataset "
                    f"({total} docs) into {output_dir}"
                )
            except Exception:
                print(f"[DRY-RUN] Would download and filter the entire materials summary dataset into {output_dir}")
            return summary

        try:
            docs = mpr.materials.summary.search(
                deprecated=False,
                fields=["material_id", "structure"],
            )


            for doc in tqdm(docs, desc="Processing structures", unit="struct", mininterval=1.0):
                try:
                    summary["requested"] += 1
                    mat_id = doc.get("material_id")
                    struct_dict = doc.get("structure")

                    if not mat_id or not struct_dict:
                        summary["errors"] += 1
                        continue

                    # Reconstruct structure
                    original_struct = Structure.from_dict(struct_dict)

                    # Optional: space group stability across tolerance grid on original/conventional cell
                    if bool(filters.get("require_spacegroup_stability", False)):
                        symprecs_list = filters.get("symprecs") or [0.01, 0.05, 0.1]
                        angle_tols_list = filters.get("angle_tolerances") or [0.1, 1.0, 2.5, 5.0]
                        grid = compute_spacegroup_grid(original_struct, symprecs_list, angle_tols_list)
                        if not is_spacegroup_stable(grid):
                            summary["filtered_out"] += 1
                            continue

                    # Force Niggli-reduced lattice built from the conventional cell
                    std_struct = niggli_reduce(original_struct, symprec=symprec, angle_tolerance=angle_tolerance)

                    # Space group number from conventional cell (for crystal system)
                    sga_conv = SpacegroupAnalyzer(original_struct, symprec=symprec, angle_tolerance=angle_tolerance)
                    sg_num = sga_conv.get_space_group_number()

                    # Optional: check reduced-cell crystal-system consistency (original script semantics)
                    if bool(filters.get("check_reduced_cell_consistency", False)) and sg_num:
                        rtol = float(filters.get("rtol", 1e-5))
                        vmax = filters.get("max_volume")
                        if not check_reduced_cell_consistency(original_struct, sg_num, symprec=symprec, angle_tolerance=angle_tolerance, rtol=rtol, vmax=vmax):
                            summary["filtered_out"] += 1
                            continue

                    # Apply base filters on standardized structure (atom count and volume)
                    if not passes_filters(std_struct, filters):
                        summary["filtered_out"] += 1
                        continue

                    # Write CIF
                    out_path = output_dir / f"{mat_id}.cif"
                    if skip_existing and out_path.exists():
                        summary["skipped_existing"] += 1
                        continue

                    _write_cif_from_struct(
                        std_struct,
                        out_path,
                        sg_num=sg_num,
                        sg_symbol=sga_conv.get_space_group_symbol()
                    )
                    summary["downloaded"] += 1

                except Exception as e:
                    id_repr = mat_id if mat_id else "<unknown>"
                    print(f"Error processing material_id={id_repr}: {e}", file=sys.stderr)
                    summary["errors"] += 1

        except Exception as e:
            print(f"FATAL: mp_api query failed: {e}", file=sys.stderr)
            summary["errors"] += 1

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materials Project CIF downloader (mp_api-based).")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--dry-run", action="store_true", help="Plan queries and show intent without downloading.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    # Config schema with defaults
    output_dir = Path(cfg.get("output_directory", "/data/raw_cif"))
    filters = cfg.get("filters", {}) or {}
    representation = cfg.get("representation", {}) or {}
    skip_existing = bool(cfg.get("skip_existing", True))

    ensure_output_dir(output_dir)
    api_key = get_api_key()

    # Log planned operation
    print("\n--- Downloader configuration ---")
    print(f"Output directory:           {output_dir}")
    print(f"Lattice standardization:    niggli")
    print(f"symprec / angle_tolerance:  {representation.get('symprec', 0.01)} / {representation.get('angle_tolerance', 5.0)}")
    print(f"Skip existing:              {skip_existing}")
    print("Filters:")
    print(f"  max_atoms:                       {filters.get('max_atoms')}")
    print(f"  min_volume:                      {filters.get('min_volume')}")
    print(f"  max_volume:                      {filters.get('max_volume')}")
    print(f"  require_spacegroup_stability:    {filters.get('require_spacegroup_stability')}")
    print(f"  symprecs:                        {filters.get('symprecs')}")
    print(f"  angle_tolerances:                {filters.get('angle_tolerances')}")
    print(f"  check_reduced_cell_consistency:  {filters.get('check_reduced_cell_consistency')}")
    print(f"  rtol:                            {filters.get('rtol')}")
    print("--------------------------------\n")

    # Download entire DB using mp_api SummaryRester with filters and lattice standardization
    summary = download_cifs_entire_db(
        api_key=api_key,
        output_dir=output_dir,
        dry_run=args.dry_run,
        filters=filters,
        representation=representation,
        skip_existing=skip_existing,
    )

    print("\n--- Download summary ---")
    print(f"Requested:         {summary['requested']}")
    print(f"Downloaded:        {summary['downloaded']}")
    print(f"Filtered out:      {summary['filtered_out']}")
    print(f"Skipped existing:  {summary['skipped_existing']}")
    print(f"Errors:            {summary['errors']}")
    print("-------------------------")

    # Exit code: 0 if all requested were either downloaded/filtered or already existed; 1 if any errors
    if summary["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
