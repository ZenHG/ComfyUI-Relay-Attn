# -*- coding: utf-8 -*-
"""Same-seed image quality gate for collaborative attention A/B runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@dataclass(frozen=True)
class QualityThresholds:
    ssim_min: float = 0.99
    psnr_min_db: float = 36.0
    lpips_max: float = 0.02


def evaluate_metrics(metrics: dict[str, float], thresholds: QualityThresholds) -> dict:
    return {
        "ssim_pass": metrics["ssim"] >= thresholds.ssim_min,
        "psnr_pass": metrics["psnr_db"] >= thresholds.psnr_min_db,
        "lpips_pass": metrics["lpips"] <= thresholds.lpips_max,
    }


def compare_images(reference: Path, candidate: Path, thresholds: QualityThresholds) -> dict:
    import lpips

    reference_rgb = np.asarray(Image.open(reference).convert("RGB"), dtype=np.float32)
    candidate_rgb = np.asarray(Image.open(candidate).convert("RGB"), dtype=np.float32)
    if reference_rgb.shape != candidate_rgb.shape:
        raise ValueError(
            f"image shape mismatch: reference={reference_rgb.shape}, candidate={candidate_rgb.shape}"
        )
    reference_tensor = torch.from_numpy(reference_rgb.copy()).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    candidate_tensor = torch.from_numpy(candidate_rgb.copy()).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    perceptual = lpips.LPIPS(net="alex")
    metrics = {
        "ssim": float(
            structural_similarity(
                reference_rgb,
                candidate_rgb,
                channel_axis=-1,
                data_range=255,
            )
        ),
        "psnr_db": float(
            peak_signal_noise_ratio(reference_rgb, candidate_rgb, data_range=255)
        ),
        "lpips": float(perceptual(reference_tensor, candidate_tensor).item()),
        "relative_l2": float(
            np.linalg.norm(reference_rgb - candidate_rgb) / np.linalg.norm(reference_rgb)
        ),
    }
    checks = evaluate_metrics(metrics, thresholds)
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "thresholds": asdict(thresholds),
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ssim-min", type=float, default=0.99)
    parser.add_argument("--psnr-min", type=float, default=36.0)
    parser.add_argument("--lpips-max", type=float, default=0.02)
    args = parser.parse_args()
    thresholds = QualityThresholds(args.ssim_min, args.psnr_min, args.lpips_max)
    result = compare_images(args.reference, args.candidate, thresholds)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
