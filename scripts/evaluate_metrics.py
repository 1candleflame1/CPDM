#!/usr/bin/env python3
"""Evaluate CPDM outputs with PSNR, SSIM, image MSE, and NIQE.

PSNR/MSE use RGB values in [0, 1]. SSIM follows the common MATLAB/SwinIR
11x11 Gaussian-window implementation and averages the three RGB channels.
NIQE uses the official pristine model and 96x96 blocks. Because CPDM outputs
are 64x64, images are bicubically resized to 192x192 by default before NIQE.
The CPDM paper does not document this 64x64 NIQE preprocessing choice.

The NIQE implementation is adapted from BasicSR (Apache-2.0).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import gamma


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", default="eval64/generate")
    parser.add_argument("--gt-dir", default="eval64/gt")
    parser.add_argument("--output-dir", default="eval64/metrics")
    parser.add_argument(
        "--niqe-params",
        default=str(Path(__file__).with_name("niqe_pris_params.npz")),
    )
    parser.add_argument(
        "--niqe-size",
        type=int,
        default=192,
        help="Square size used before NIQE; 0 keeps the native size.",
    )
    return parser.parse_args()


def image_key(path, role):
    stem = path.stem
    suffix = "generate" if role == "generated" else "gt"
    return stem[: -len(suffix)] if stem.lower().endswith(suffix) else stem


def index_images(directory, role):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    images = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            key = image_key(path, role)
            if key in images:
                raise ValueError(f"Duplicate image key {key!r}: {images[key]} and {path}")
            images[key] = path
    if not images:
        raise ValueError(f"No images found in {directory}")
    return images


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def calculate_mse_psnr(generated, gt):
    generated = generated.astype(np.float64) / 255.0
    gt = gt.astype(np.float64) / 255.0
    mse = float(np.mean((generated - gt) ** 2))
    psnr = float("inf") if mse == 0 else -10.0 * math.log10(mse)
    return mse, psnr


def ssim_channel(image1, image2):
    image1 = image1.astype(np.float64)
    image2 = image2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = kernel @ kernel.T
    mu1 = cv2.filter2D(image1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(image2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu12 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = cv2.filter2D(image1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(image2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(image1 * image2, -1, window)[5:-5, 5:-5] - mu12
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(score.mean())


def calculate_ssim(generated, gt):
    if generated.shape != gt.shape:
        raise ValueError(f"SSIM shape mismatch: {generated.shape} vs {gt.shape}")
    if generated.shape[0] < 11 or generated.shape[1] < 11:
        raise ValueError("SSIM requires images at least 11x11")
    return float(np.mean([ssim_channel(generated[..., i], gt[..., i]) for i in range(3)]))


def estimate_aggd_param(block):
    block = block.flatten()
    gam = np.arange(0.2, 10.001, 0.001)
    r_gam = gamma(2 / gam) ** 2 / (gamma(1 / gam) * gamma(3 / gam))
    left_std = np.sqrt(np.mean(block[block < 0] ** 2)) if np.any(block < 0) else 0.0
    right_std = np.sqrt(np.mean(block[block > 0] ** 2)) if np.any(block > 0) else 0.0
    gammahat = left_std / max(right_std, 1e-12)
    rhat = np.mean(np.abs(block)) ** 2 / max(np.mean(block**2), 1e-12)
    rhatnorm = rhat * (gammahat**3 + 1) * (gammahat + 1) / max((gammahat**2 + 1) ** 2, 1e-12)
    alpha = gam[np.argmin((r_gam - rhatnorm) ** 2)]
    beta_l = left_std * np.sqrt(gamma(1 / alpha) / gamma(3 / alpha))
    beta_r = right_std * np.sqrt(gamma(1 / alpha) / gamma(3 / alpha))
    return alpha, beta_l, beta_r


def compute_feature(block):
    alpha, beta_l, beta_r = estimate_aggd_param(block)
    feature = [alpha, (beta_l + beta_r) / 2]
    shifts = ((0, 1), (1, 0), (1, 1), (1, -1))
    for shift in shifts:
        shifted = np.roll(block, shift, axis=(0, 1))
        alpha, beta_l, beta_r = estimate_aggd_param(block * shifted)
        mean = (beta_r - beta_l) * gamma(2 / alpha) / gamma(1 / alpha)
        feature.extend((alpha, mean, beta_l, beta_r))
    return feature


def niqe_features(image, gaussian_window, block_h=96, block_w=96):
    h, w = image.shape
    num_block_h = h // block_h
    num_block_w = w // block_w
    if not num_block_h or not num_block_w:
        raise ValueError(f"NIQE needs at least {block_h}x{block_w}, got {image.shape}")
    image = image[: num_block_h * block_h, : num_block_w * block_w]
    features = []
    for scale in (1, 2):
        mu = ndimage.convolve(image, gaussian_window, mode="nearest")
        sigma = np.sqrt(
            np.abs(ndimage.convolve(image**2, gaussian_window, mode="nearest") - mu**2)
        )
        normalized = (image - mu) / (sigma + 1)
        scale_features = []
        for col in range(num_block_w):
            for row in range(num_block_h):
                block = normalized[
                    row * block_h // scale : (row + 1) * block_h // scale,
                    col * block_w // scale : (col + 1) * block_w // scale,
                ]
                scale_features.append(compute_feature(block))
        features.append(np.asarray(scale_features))
        if scale == 1:
            image = cv2.resize(
                image / 255.0,
                (image.shape[1] // 2, image.shape[0] // 2),
                interpolation=cv2.INTER_LINEAR,
            ) * 255.0
    return np.concatenate(features, axis=1)


def rgb_to_matlab_y(image):
    image = image.astype(np.float64) / 255.0
    return 65.481 * image[..., 0] + 128.553 * image[..., 1] + 24.966 * image[..., 2] + 16.0


def calculate_niqe(image, mu_pris, cov_pris, gaussian_window, niqe_size):
    if niqe_size:
        image = cv2.resize(image, (niqe_size, niqe_size), interpolation=cv2.INTER_CUBIC)
    y = rgb_to_matlab_y(image)
    features = niqe_features(y, gaussian_window)
    mu_dist = np.nanmean(features, axis=0)
    valid_features = features[~np.isnan(features).any(axis=1)]
    cov_dist = np.cov(valid_features, rowvar=False)
    diff = mu_pris - mu_dist
    invcov = np.linalg.pinv((cov_pris + cov_dist) / 2)
    return float(np.sqrt(np.maximum(diff @ invcov @ diff.T, 0)))


def main():
    args = parse_args()
    generated = index_images(args.generated_dir, "generated")
    gt = index_images(args.gt_dir, "gt")
    missing_gt = sorted(set(generated) - set(gt))
    missing_generated = sorted(set(gt) - set(generated))
    if missing_gt or missing_generated:
        raise ValueError(
            f"Pairing mismatch: missing GT={missing_gt[:10]}, missing generated={missing_generated[:10]}"
        )

    params = np.load(args.niqe_params)
    mu_pris = np.ravel(params["mu_pris_param"])
    cov_pris = params["cov_pris_param"]
    gaussian_window = params["gaussian_window"]

    rows = []
    for index, key in enumerate(sorted(generated), 1):
        pred = read_rgb(generated[key])
        target = read_rgb(gt[key])
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch for {key}: {pred.shape} vs {target.shape}")
        mse, psnr = calculate_mse_psnr(pred, target)
        row = {
            "key": key,
            "generated": generated[key].name,
            "gt": gt[key].name,
            "psnr": psnr,
            "ssim": calculate_ssim(pred, target),
            "mse": mse,
            "niqe": calculate_niqe(pred, mu_pris, cov_pris, gaussian_window, args.niqe_size),
        }
        rows.append(row)
        if index % 25 == 0 or index == len(generated):
            print(f"Evaluated {index}/{len(generated)}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "images": len(rows),
        "psnr": float(np.mean([row["psnr"] for row in rows])),
        "ssim": float(np.mean([row["ssim"] for row in rows])),
        "mse": float(np.mean([row["mse"] for row in rows])),
        "niqe": float(np.mean([row["niqe"] for row in rows])),
        "protocol": {
            "psnr_mse": "RGB [0,1], per-image score then dataset mean",
            "ssim": "RGB mean, 11x11 Gaussian window sigma=1.5, data range 255",
            "niqe": f"official pristine parameters, bicubic resize to {args.niqe_size}x{args.niqe_size}, 96x96 blocks",
            "warning": "The paper does not specify NIQE preprocessing for 64x64 images.",
        },
        "paper_cpdm_lsui": {"psnr": 25.11, "ssim": 0.88, "mse": 0.0056, "niqe": 2.85},
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nCPDM evaluation")
    print(f"Images: {summary['images']}")
    print(f"PSNR : {summary['psnr']:.4f} dB")
    print(f"SSIM : {summary['ssim']:.6f}")
    print(f"MSE  : {summary['mse']:.8f}")
    print(f"NIQE : {summary['niqe']:.4f}")
    paper = summary["paper_cpdm_lsui"]
    print("\nComparison with paper CPDM/LSUI table")
    print("Metric     Current       Paper        Delta")
    for name in ("psnr", "ssim", "mse", "niqe"):
        current = summary[name]
        print(f"{name.upper():5s}  {current:11.6f}  {paper[name]:11.6f}  {current - paper[name]:+11.6f}")
    print(f"CSV  : {csv_path}")
    print(f"JSON : {summary_path}")


if __name__ == "__main__":
    main()
