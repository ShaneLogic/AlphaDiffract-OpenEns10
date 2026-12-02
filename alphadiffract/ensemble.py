"""
10-Model Deep Ensemble Inference API for AlphaDiffract.

Implements exact paper aggregation:
  - Crystal System (7 classes) & Space Group (230 classes): average softmax probabilities across members.
  - Lattice Parameters [a, b, c, alpha, beta, gamma]: arithmetic mean across members + optional
    symmetry-constrained refinement (Table 6 of AlphaDiffract paper), plus ensemble uncertainty (std).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .model import (
    CRYSTAL_SYSTEMS,
    SPACE_GROUP_SYMBOLS,
    AlphaDiffractModel,
)
from .preprocess import N_GRID_POINTS, load_and_preprocess, standardize_pattern


def symmetry_refine_lattice(lp: np.ndarray, cs_pred: np.ndarray) -> np.ndarray:
    """Apply crystallographic symmetry constraints to predicted Niggli lattice parameters."""
    ref = np.asarray(lp, dtype=np.float32).copy()
    cs_arr = np.asarray(cs_pred, dtype=np.int64)
    for i, cs in enumerate(cs_arr):
        if cs == 6:  # Cubic
            ref[i, :3] = ref[i, :3].mean()
            ref[i, 3:] = 90.0
        elif cs == 3:  # Tetragonal
            ref[i, 3:] = 90.0
            a, b, c = ref[i, 0], ref[i, 1], ref[i, 2]
            if abs(a - b) <= abs(b - c):
                ref[i, 0] = ref[i, 1] = 0.5 * (a + b)
            else:
                ref[i, 1] = ref[i, 2] = 0.5 * (b + c)
        elif cs == 2:  # Orthorhombic
            ref[i, 3:] = 90.0
        elif cs in (4, 5):  # Trigonal / Hexagonal
            ref[i, 4] = 90.0
            if abs(ref[i, 3] - 120.0) < abs(ref[i, 5] - 120.0):
                ref[i, 3] = 120.0
                ref[i, 5] = 90.0
                ref[i, 1] = ref[i, 2] = 0.5 * (ref[i, 1] + ref[i, 2])
            else:
                ref[i, 3] = 90.0
                ref[i, 5] = 120.0
                ref[i, 0] = ref[i, 1] = 0.5 * (ref[i, 0] + ref[i, 1])
        elif cs == 1:  # Monoclinic
            ang = ref[i, 3:]
            farthest = int(np.argmax(np.abs(ang - 90.0)))
            for j in range(3):
                if j != farthest:
                    ref[i, 3 + j] = 90.0
    return ref


class AlphaDiffractEnsemble:
    """Production-ready 10-model deep ensemble predictor for PXRD crystal structure identification."""

    def __init__(
        self,
        ckpt_paths: Sequence[str | Path],
        maxsub_path: Optional[str | Path] = None,
        device: str = "auto",
    ):
        if not ckpt_paths:
            raise ValueError("At least one checkpoint path is required.")
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.models: List[AlphaDiffractModel] = []
        self.member_info: List[Dict[str, Any]] = []
        for p in ckpt_paths:
            path = Path(p)
            model = AlphaDiffractModel(maxsub_path=maxsub_path)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
            model.load_state_dict(sd, strict=True)
            model.eval().to(self.device)
            self.models.append(model)
            self.member_info.append({
                "path": str(path.name),
                "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
                "seed": ck.get("seed") if isinstance(ck, dict) else None,
            })

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        n_models: Optional[int] = None,
        device: str = "auto",
    ) -> "AlphaDiffractEnsemble":
        """Load all `member_*.pt` weights (or a subset `n_models`) from a packaged `models/` directory."""
        d = Path(model_dir)
        cfg_path = d / "ensemble_config.json"
        if cfg_path.is_file():
            cfg = json.load(open(cfg_path))
            ckpts = [d / fn for fn in cfg["member_files"]]
        else:
            ckpts = sorted(d.glob("member_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No member_*.pt checkpoints found in {d}")
        if n_models is not None:
            ckpts = ckpts[:n_models]
        maxsub = d / "maxsub.json"
        return cls(ckpts, maxsub_path=maxsub if maxsub.is_file() else None, device=device)

    @property
    def num_models(self) -> int:
        return len(self.models)

    @torch.no_grad()
    def predict_batch(
        self,
        patterns: Union[np.ndarray, torch.Tensor],
        batch_size: int = 128,
        top_k: int = 5,
        apply_symmetry_refinement: bool = True,
        already_normalized: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Run 10-model ensemble inference on a batch of 8,192-point PXRD patterns.

        Args:
            patterns: Array/Tensor of shape (N, 8192) or (8192,).
            batch_size: Mini-batch size per forward pass.
            top_k: Number of top space-group candidates to return.
            apply_symmetry_refinement: Whether to apply crystal-system constraints to lattice predictions.
            already_normalized: Set True if input is already floored at 0 and scaled to [0, 100].

        Returns:
            Dictionary containing ensemble probabilities, predicted crystal systems & space groups,
            top-k space-group candidates, ensemble uncertainty (probability std & LP std),
            raw lattice parameters, and symmetry-refined lattice parameters.
        """
        arr = patterns.detach().cpu().numpy() if isinstance(patterns, torch.Tensor) else np.asarray(patterns, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != N_GRID_POINTS:
            raise ValueError(f"Expected shape (N, {N_GRID_POINTS}), got {arr.shape}")
        if not already_normalized:
            arr = standardize_pattern(arr)

        x_tensor = torch.from_numpy(arr.astype(np.float32))
        M = len(self.models)
        N = x_tensor.shape[0]

        all_cs = np.zeros((M, N, 7), dtype=np.float32)
        all_sg = np.zeros((M, N, 230), dtype=np.float32)
        all_lp = np.zeros((M, N, 6), dtype=np.float32)

        for m_idx, model in enumerate(self.models):
            for i in range(0, N, batch_size):
                xb = x_tensor[i : i + batch_size].to(self.device)
                out = model(xb)
                all_cs[m_idx, i : i + len(xb)] = torch.softmax(out["cs_logits"], dim=-1).cpu().numpy()
                all_sg[m_idx, i : i + len(xb)] = torch.softmax(out["sg_logits"], dim=-1).cpu().numpy()
                all_lp[m_idx, i : i + len(xb)] = out["lp"].cpu().numpy()

        cs_probs = all_cs.mean(axis=0)
        cs_std = all_cs.std(axis=0)
        sg_probs = all_sg.mean(axis=0)
        sg_std = all_sg.std(axis=0)
        lp_raw = all_lp.mean(axis=0)
        lp_std = all_lp.std(axis=0)

        cs_idx = cs_probs.argmax(axis=-1)
        sg_idx = sg_probs.argmax(axis=-1)
        lp_refined = symmetry_refine_lattice(lp_raw, cs_idx) if apply_symmetry_refinement else lp_raw.copy()

        k = min(top_k, 230)
        topk_sg_idx = np.argsort(-sg_probs, axis=-1)[:, :k]
        topk_sg_probs = np.take_along_axis(sg_probs, topk_sg_idx, axis=-1)

        return {
            "cs_idx": cs_idx,                     # 0..6
            "cs_probs": cs_probs,                 # (N, 7)
            "cs_confidence": cs_probs[np.arange(N), cs_idx],
            "cs_prob_std": cs_std[np.arange(N), cs_idx],
            "sg_number": sg_idx + 1,              # 1..230
            "sg_probs": sg_probs,                 # (N, 230)
            "sg_confidence": sg_probs[np.arange(N), sg_idx],
            "sg_prob_std": sg_std[np.arange(N), sg_idx],
            "sg_topk_numbers": topk_sg_idx + 1,   # (N, k)
            "sg_topk_probs": topk_sg_probs,       # (N, k)
            "lp_raw": lp_raw,                     # (N, 6) [a, b, c, alpha, beta, gamma]
            "lp_refined": lp_refined,             # (N, 6)
            "lp_std": lp_std,                     # (N, 6) ensemble epistemic uncertainty
        }

    def predict_file(
        self,
        path: str | Path,
        wavelength_a: Optional[float] = None,
        top_k: int = 5,
        apply_symmetry_refinement: bool = True,
    ) -> Dict[str, Any]:
        """Predict crystal system, top-k space groups, and lattice parameters for one PXRD file."""
        pat = load_and_preprocess(path, wavelength_a=wavelength_a)
        res = self.predict_batch(
            pat[None, :],
            batch_size=1,
            top_k=top_k,
            apply_symmetry_refinement=apply_symmetry_refinement,
            already_normalized=True,
        )
        cs_i = int(res["cs_idx"][0])
        sg_n = int(res["sg_number"][0])
        topk = [
            {
                "space_group_number": int(num),
                "space_group_symbol": SPACE_GROUP_SYMBOLS[int(num) - 1],
                "probability": round(float(prob), 4),
            }
            for num, prob in zip(res["sg_topk_numbers"][0], res["sg_topk_probs"][0])
        ]
        lp_r = res["lp_refined"][0].tolist()
        lp_raw = res["lp_raw"][0].tolist()
        lp_u = res["lp_std"][0].tolist()
        return {
            "file": str(path),
            "num_ensemble_models": self.num_models,
            "crystal_system": CRYSTAL_SYSTEMS[cs_i],
            "crystal_system_confidence": round(float(res["cs_confidence"][0]), 4),
            "crystal_system_probs": {CRYSTAL_SYSTEMS[j]: round(float(res["cs_probs"][0, j]), 4) for j in range(7)},
            "space_group_number": sg_n,
            "space_group_symbol": SPACE_GROUP_SYMBOLS[sg_n - 1],
            "space_group_confidence": round(float(res["sg_confidence"][0]), 4),
            "space_group_topk": topk,
            "lattice_refined_niggli": {
                "a_A": round(lp_r[0], 3),
                "b_A": round(lp_r[1], 3),
                "c_A": round(lp_r[2], 3),
                "alpha_deg": round(lp_r[3], 2),
                "beta_deg": round(lp_r[4], 2),
                "gamma_deg": round(lp_r[5], 2),
            },
            "lattice_raw_niggli": [round(v, 3) for v in lp_raw],
            "lattice_ensemble_std": [round(v, 3) for v in lp_u],
        }
