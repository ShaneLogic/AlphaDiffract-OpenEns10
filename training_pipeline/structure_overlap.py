#!/usr/bin/env python3

# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/blob/main/LICENSE

"""
structure_overlap.py
====================

Find equivalent (overlapping) crystal structures shared between TWO datasets,
using composition + space-group grouping followed by structure-fingerprint
clustering.

This is the "overlaps" step of a structure-similarity analysis. Two independent
structure datasets are compared, and for every group of structures that share
the same composition and space group AND turn out to be structurally equivalent
(by hierarchical clustering of their fingerprints), the corresponding filenames
from each dataset are written to a CSV.

--------------------------------------------------------------------------------
REQUIRED INPUT COLUMNS
--------------------------------------------------------------------------------
Two dataset files (CSV or gzipped CSV, e.g. data.csv or data.csv.gz). Each MUST
contain the following columns. The default names are shown; every name can be
overridden with a command-line flag if your columns are named differently.

  * filename    (--filename-col)
        A unique identifier / filename for each structure (string). These are the
        values written to the output overlaps file.

  * ssf         (--ssf-col)
        The site/structure fingerprint for each structure -- e.g. a CrystalNN-
        based fingerprint (pymatgen CrystalNNFingerprint). It must be stored as a
        FIXED-LENGTH numeric vector serialized to a string, e.g.
        "[0.0, 1.73, 0.31, ...]". Every fingerprint within a dataset must have the
        same length. Rows whose fingerprint is missing or cannot be parsed are
        dropped before analysis.

  * spacegroup  (--spacegroup-col)
        Integer space-group number (1-230). Used to derive the crystal system and
        as a grouping key.

  * formula     (--formula-col)
        Chemical formula as space-separated "element[count]" tokens, e.g.
        "Fe2 O3", "Na Cl", "Ca1 Ti1 O3". Parsed into a normalized composition and
        used as a grouping key.

Optionally, for each dataset you may supply a "valid ids" file: a header-less,
single-column CSV listing the filenames to keep. All other rows are discarded
before analysis. (This mirrors a pre-filtering step such as keeping only CIFs
below some atom-count limit.)

--------------------------------------------------------------------------------
OUTPUT
--------------------------------------------------------------------------------
A CSV (default: overlaps.csv) with two columns:

    filename_<label_a>, filename_<label_b>

Each row is one composition + space-group group that contains at least one
fingerprint cluster shared by both datasets. Each cell holds the list of
filenames from that dataset belonging to the group.

--------------------------------------------------------------------------------
EXAMPLE
--------------------------------------------------------------------------------
    python structure_overlap.py datasetA.csv.gz datasetB.csv.gz \
        --label-a matproj --label-b icsd \
        --valid-a datasetA_valid.csv --valid-b datasetB_valid.csv \
        --threshold 0.9 --output overlaps.csv

Dependencies: numpy, pandas, scipy. (tqdm is optional, only for a progress bar.)
"""

import argparse
import ast
import re
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

# tqdm is optional: it only provides a progress bar for fingerprint parsing.
try:
    from tqdm import tqdm

    tqdm.pandas()
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


# ---------------------------------------------------------------------------
# Parsing / feature helpers
# ---------------------------------------------------------------------------
def parse_fingerprint(value):
    """
    Parse a stored SSF fingerprint into a plain Python list of numbers.

    Fingerprints are expected to be stored as the string form of a numeric list,
    e.g. "[0.1, 0.2, ...]". Returns None if the value is missing or cannot be
    parsed, so the row can be dropped downstream. ``ast.literal_eval`` is used
    instead of ``eval`` so that only literals are evaluated (never arbitrary
    code).
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if isinstance(value, float):  # missing values arrive as NaN floats
        return None
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return None
    if isinstance(parsed, (list, tuple, np.ndarray)):
        return list(parsed)
    return None


def get_crystal_system(spacegroup):
    """Map a space-group number (1-230) to a crystal-system index (0-7)."""
    try:
        x = int(spacegroup)
    except (TypeError, ValueError):
        return 0
    if x <= 0:      # N/A
        return 0
    elif x <= 2:    # Triclinic
        return 1
    elif x <= 15:   # Monoclinic
        return 2
    elif x <= 74:   # Orthorhombic
        return 3
    elif x <= 142:  # Tetragonal
        return 4
    elif x <= 167:  # Trigonal
        return 5
    elif x <= 194:  # Hexagonal
        return 6
    else:           # Cubic
        return 7


def get_composition(formula):
    """
    Parse a formula string ("Fe2 O3", "Na Cl", ...) into a normalized,
    alphabetically-sorted composition dictionary {element: relative_occupancy}.

    Occupancies are divided by the smallest occupancy so that, e.g., "Fe2 O3" and
    "Fe4 O6" map to the same composition. Returns None on failure.
    """
    if not isinstance(formula, str):
        return None
    species = []
    occupancies = []
    for token in formula.split(" "):
        if not token:
            continue
        matches = re.findall(r"([a-zA-Z]+)(-?\d+(?:\.\d+)?)?", token)
        if not matches:
            continue
        element, count = matches[0]
        if count == "":
            species.append(element)
            occupancies.append(1.0)
        elif float(count) > 0:
            species.append(element)
            occupancies.append(float(count))
    if not occupancies:
        return None
    species = np.array(species)
    occupancies = np.array(occupancies)
    occupancies /= occupancies.min()
    order = np.argsort(species)
    return dict(zip(species[order], occupancies[order]))


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def has_shared_cluster(ssf_a, ssf_b, threshold=0.9, method="complete", metric="euclidean"):
    """
    Cluster the combined fingerprints of two groups (one from each dataset) and
    report whether any resulting cluster contains structures from BOTH datasets.

    Fingerprints from the two groups are concatenated (dataset-A rows first),
    hierarchically clustered, and cut into flat clusters at ``threshold``. If any
    cluster mixes at least one dataset-A structure with at least one dataset-B
    structure, the two groups genuinely overlap and this returns True.
    """
    n_a = len(ssf_a)
    idx_a = set(range(n_a))  # combined indices belonging to dataset A

    combined = np.concatenate([ssf_a, ssf_b], axis=0)
    if len(combined) < 2:
        # Need at least two structures to form a comparison; a single structure
        # cannot demonstrate an overlap.
        return False

    labels = fcluster(
        linkage(combined, method=method, metric=metric),
        t=threshold,
        criterion="distance",
    )

    for cluster_id in set(labels):
        members = {i for i, v in enumerate(labels) if v == cluster_id}
        has_a = len(members & idx_a) > 0
        has_b = len(members - idx_a) > 0
        if has_a and has_b:
            return True
    return False


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def preprocess(df, filename_col, ssf_col, spacegroup_col, formula_col,
               valid_ids=None, label=""):
    """Filter, parse fingerprints, drop nulls, and add grouping keys."""
    df = df.copy()

    if valid_ids is not None:
        before = len(df)
        df = df[df[filename_col].isin(valid_ids)].reset_index(drop=True)
        print(f"[{label}] valid-id filter: kept {len(df)} / {before} rows")

    # Parse the stored fingerprint strings into numeric vectors.
    if _HAS_TQDM:
        df[ssf_col] = df[ssf_col].progress_apply(parse_fingerprint)
    else:
        df[ssf_col] = df[ssf_col].apply(parse_fingerprint)

    # Drop rows whose fingerprint could not be parsed.
    n_before = len(df)
    df = df[df[ssf_col].notnull()].reset_index(drop=True)
    dropped = n_before - len(df)
    if dropped:
        print(f"[{label}] dropped {dropped} row(s) with missing/invalid fingerprints")

    if df.empty:
        raise ValueError(f"[{label}] no valid structures remain after preprocessing.")

    # All fingerprints in a dataset must share the same length.
    lengths = {len(v) for v in df[ssf_col]}
    if len(lengths) > 1:
        raise ValueError(
            f"[{label}] fingerprints have inconsistent lengths {sorted(lengths)}; "
            f"every fingerprint must be the same fixed length."
        )

    # Derived grouping keys.
    df["crystal_system"] = df[spacegroup_col].apply(get_crystal_system)
    df["composition_str"] = df[formula_col].apply(get_composition).apply(str)
    return df


def group_structures(df, filename_col, ssf_col, spacegroup_col):
    """Group structures by composition + crystal system + space group."""
    return df.groupby(
        ["composition_str", "crystal_system", spacegroup_col], as_index=False
    )[[filename_col, ssf_col]].agg(list)


def find_overlaps(groups_a, groups_b, filename_col, ssf_col, spacegroup_col,
                  label_a, label_b, threshold, method, metric):
    """Merge the two grouped datasets and confirm overlaps via fingerprint clustering."""
    merged = groups_a.merge(
        groups_b,
        how="outer",
        on=["composition_str", "crystal_system", spacegroup_col],
        suffixes=(f"_{label_a}", f"_{label_b}"),
    )

    fa, fb = f"{filename_col}_{label_a}", f"{filename_col}_{label_b}"
    sa, sb = f"{ssf_col}_{label_a}", f"{ssf_col}_{label_b}"

    # Candidate overlaps: groups present in BOTH datasets by composition +
    # symmetry alone.
    both = merged[merged[fa].notna() & merged[fb].notna()].reset_index(drop=True)
    print(f"candidate groups present in both datasets: {len(both)}")

    if both.empty:
        return both[[fa, fb]]

    # Confirm each candidate by clustering fingerprints: keep only groups where
    # at least one cluster mixes structures from both datasets.
    keep = both.apply(
        lambda row: has_shared_cluster(
            row[sa], row[sb], threshold=threshold, method=method, metric=metric
        ),
        axis=1,
    )
    overlaps = both[keep].reset_index(drop=True)
    print(f"confirmed overlapping groups (shared fingerprint cluster): {len(overlaps)}")
    return overlaps[[fa, fb]]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset_a", help="Path to first dataset (CSV or .csv.gz)")
    parser.add_argument("dataset_b", help="Path to second dataset (CSV or .csv.gz)")
    parser.add_argument("-o", "--output", default="overlaps.csv",
                        help="Output CSV path (default: overlaps.csv)")
    parser.add_argument("--label-a", default="a",
                        help="Short label/suffix for dataset A (default: a)")
    parser.add_argument("--label-b", default="b",
                        help="Short label/suffix for dataset B (default: b)")
    parser.add_argument("--valid-a", default=None,
                        help="Optional header-less CSV of valid filenames to keep for dataset A")
    parser.add_argument("--valid-b", default=None,
                        help="Optional header-less CSV of valid filenames to keep for dataset B")
    parser.add_argument("--threshold", type=float, default=0.9,
                        help="Clustering distance threshold (default: 0.9)")
    parser.add_argument("--linkage", dest="method", default="complete",
                        help="scipy linkage method (default: complete)")
    parser.add_argument("--metric", default="euclidean",
                        help="Distance metric (default: euclidean)")
    parser.add_argument("--filename-col", default="filename",
                        help="Name of the filename/id column (default: filename)")
    parser.add_argument("--ssf-col", default="ssf",
                        help="Name of the fingerprint column (default: ssf)")
    parser.add_argument("--spacegroup-col", default="spacegroup",
                        help="Name of the space-group column (default: spacegroup)")
    parser.add_argument("--formula-col", default="formula",
                        help="Name of the formula column (default: formula)")
    args = parser.parse_args()

    if args.label_a == args.label_b:
        parser.error("--label-a and --label-b must be different")

    required = [args.filename_col, args.ssf_col, args.spacegroup_col, args.formula_col]

    print(f"Loading dataset A ({args.label_a}): {args.dataset_a}")
    df_a = pd.read_csv(args.dataset_a)
    print(f"Loading dataset B ({args.label_b}): {args.dataset_b}")
    df_b = pd.read_csv(args.dataset_b)

    for name, df in [(args.label_a, df_a), (args.label_b, df_b)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            sys.exit(
                f"ERROR: dataset '{name}' is missing required column(s): {missing}\n"
                f"       columns present: {list(df.columns)}"
            )

    valid_a = pd.read_csv(args.valid_a, header=None)[0].tolist() if args.valid_a else None
    valid_b = pd.read_csv(args.valid_b, header=None)[0].tolist() if args.valid_b else None

    df_a = preprocess(df_a, args.filename_col, args.ssf_col, args.spacegroup_col,
                      args.formula_col, valid_a, label=args.label_a)
    df_b = preprocess(df_b, args.filename_col, args.ssf_col, args.spacegroup_col,
                      args.formula_col, valid_b, label=args.label_b)

    groups_a = group_structures(df_a, args.filename_col, args.ssf_col, args.spacegroup_col)
    groups_b = group_structures(df_b, args.filename_col, args.ssf_col, args.spacegroup_col)
    print(f"[{args.label_a}] groups: {len(groups_a)}")
    print(f"[{args.label_b}] groups: {len(groups_b)}")

    overlaps = find_overlaps(
        groups_a, groups_b,
        args.filename_col, args.ssf_col, args.spacegroup_col,
        args.label_a, args.label_b,
        args.threshold, args.method, args.metric,
    )

    overlaps.to_csv(args.output, index=False)
    print(f"Wrote {len(overlaps)} overlapping group(s) to {args.output}")


if __name__ == "__main__":
    main()
