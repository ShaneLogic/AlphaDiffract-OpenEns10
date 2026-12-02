"""
PXRD pattern loading, Bragg wavelength conversion, and normalization utilities.

Converts arbitrary experimental or simulated powder X-ray diffraction patterns
(e.g., Cu K-alpha 1.5406 A, Mo K-alpha 0.7107 A, Co K-alpha 1.7890 A, or
synchrotron 20 keV 0.6199 A) onto the standard AlphaDiffract input grid:
  - Energy / wavelength : 20 keV (lambda = 0.61992 A)
  - 2-theta range       : [5.0, 20.0] degrees
  - Grid resolution     : 8,192 equally spaced points
  - Intensity range     : floored at 0 and min-max scaled to [0.0, 100.0]
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

TARGET_WAVELENGTH_A = 0.61992  # 20 keV synchrotron X-ray in Angstrom
TWO_THETA_MIN_DEG = 5.0
TWO_THETA_MAX_DEG = 20.0
N_GRID_POINTS = 8192

COMMON_WAVELENGTHS_A: Dict[str, float] = {
    "CuKa": 1.5406,
    "CuKa_avg": 1.541838,
    "MoKa": 0.71073,
    "CoKa": 1.78897,
    "FeKa": 1.93604,
    "CrKa": 2.28970,
    "AgKa": 0.55941,
    "20keV": 0.61992,
}


def load_xy_file(path: str | Path, default_wavelength: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """
    Parse a two-column PXRD text file (.xy, .txt, .csv, .dat, or RRUFF XY_Processed format).
    Automatically detects wavelength metadata from RRUFF/comment headers if present.
    """
    path = Path(path)
    text = path.read_text(encoding="latin-1", errors="ignore")
    detected_wl: Optional[float] = None
    xs, ys = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("#", "!", ";", "//")):
            up = s.upper()
            if "WAVELENGTH" in up or "X-RAY" in up or "LAMBDA" in up:
                m = re.search(r"(\d+\.\d+)", s)
                if m:
                    val = float(m.group(1))
                    if 0.1 < val < 3.5:
                        detected_wl = val
            continue
        parts = re.split(r"[,\s;\t]+", s)
        if len(parts) >= 2:
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError:
                continue

    if len(xs) < 10:
        raise ValueError(f"Could not parse enough (2theta, intensity) points from {path} (found {len(xs)})")

    wl = detected_wl if detected_wl is not None else default_wavelength
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), wl


def standardize_pattern(intensity: np.ndarray) -> np.ndarray:
    """Floor negative values at 0 and min-max normalize intensity to [0, 100]."""
    y = np.asarray(intensity, dtype=np.float32)
    y = np.maximum(y, 0.0)
    if y.ndim == 1:
        ymin, ymax = float(y.min()), float(y.max())
        return (y - ymin) / (ymax - ymin) * 100.0 if ymax > ymin else np.zeros_like(y)
    ymin = y.min(axis=-1, keepdims=True)
    ymax = y.max(axis=-1, keepdims=True)
    denom = ymax - ymin
    return np.where(denom > 0, (y - ymin) / np.maximum(denom, 1e-12) * 100.0, np.zeros_like(y))


def convert_to_model_grid(
    two_theta_deg: np.ndarray,
    intensity: np.ndarray,
    wavelength_a: float = 1.541838,
    strict_coverage: bool = False,
) -> np.ndarray:
    """
    Convert a (2theta, intensity) diffraction pattern measured at `wavelength_a` (in Angstrom)
    via Bragg's law to equivalent 20 keV (0.61992 A) 2-theta in [5, 20] deg, linearly
    interpolated onto 8,192 points and normalized to [0, 100].

    Note: If your data is already at 20 keV (lambda = 0.61992 A) on [5, 20] deg with 8,192 points,
    this performs exact standardization without angular distortion.
    """
    tt = np.asarray(two_theta_deg, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    if tt.shape != inten.shape or tt.ndim != 1:
        raise ValueError("two_theta_deg and intensity must be 1D arrays of equal length.")

    if abs(wavelength_a - TARGET_WAVELENGTH_A) > 1e-4:
        sin_th_exp = np.sin(np.deg2rad(tt * 0.5))
        sin_th_new = sin_th_exp * (TARGET_WAVELENGTH_A / float(wavelength_a))
        valid = (sin_th_new > 0.0) & (sin_th_new < 1.0)
        if valid.sum() < 10:
            raise ValueError(f"Bragg conversion left too few valid points (wavelength={wavelength_a} A).")
        tt = 2.0 * np.rad2deg(np.arcsin(sin_th_new[valid]))
        inten = inten[valid]

    order = np.argsort(tt)
    tt = tt[order]
    inten = inten[order]

    if strict_coverage and (tt[0] > TWO_THETA_MIN_DEG + 0.2 or tt[-1] < TWO_THETA_MAX_DEG - 0.2):
        raise ValueError(
            f"Converted 2theta range [{tt[0]:.2f}, {tt[-1]:.2f}] deg does not cover "
            f"[{TWO_THETA_MIN_DEG}, {TWO_THETA_MAX_DEG}] deg."
        )

    grid = np.linspace(TWO_THETA_MIN_DEG, TWO_THETA_MAX_DEG, N_GRID_POINTS, dtype=np.float64)
    y_interp = np.interp(grid, tt, inten, left=0.0, right=0.0).astype(np.float32)
    return standardize_pattern(y_interp)


def load_and_preprocess(
    path: str | Path,
    wavelength_a: Optional[float] = None,
    strict_coverage: bool = False,
) -> np.ndarray:
    """
    Convenience helper: load a single .xy/.txt/.csv or .npy pattern and return
    a model-ready float32 array of shape (8192,) normalized to [0, 100].
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        if arr.ndim == 1 and arr.shape[0] == N_GRID_POINTS:
            return standardize_pattern(arr)
        if arr.ndim == 2 and arr.shape[1] == 2:
            wl = wavelength_a if wavelength_a is not None else 1.541838
            return convert_to_model_grid(arr[:, 0], arr[:, 1], wavelength_a=wl, strict_coverage=strict_coverage)
        raise ValueError(f"Unsupported .npy shape {arr.shape} in {p}; expected (8192,) or (N, 2).")

    tt, inten, det_wl = load_xy_file(p, default_wavelength=wavelength_a)
    wl = wavelength_a if wavelength_a is not None else (det_wl if det_wl is not None else 1.541838)
    return convert_to_model_grid(tt, inten, wavelength_a=wl, strict_coverage=strict_coverage)
