from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def image_to_numpy(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def lpips_score(a: np.ndarray, b: np.ndarray, metric: torch.nn.Module, device: torch.device) -> float:
    ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)
    tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(device)
    ta = ta * 2.0 - 1.0
    tb = tb * 2.0 - 1.0
    with torch.no_grad():
        return float(metric(ta, tb).item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSNR/MSE/SSIM/LPIPS from saved image pairs.")
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--distorted-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    clean_files = sorted(args.clean_dir.glob("*.png"))
    if not clean_files:
        raise FileNotFoundError(f"No PNG files found in {args.clean_dir}")

    device = torch.device(args.device)
    import lpips  # local import to keep base script import-light

    lpips_metric = lpips.LPIPS(net="alex").to(device)
    lpips_metric.eval()

    rows: list[dict[str, float | str]] = []
    for clean_path in clean_files:
        dist_path = args.distorted_dir / clean_path.name
        if not dist_path.exists():
            continue
        clean = image_to_numpy(clean_path)
        dist = image_to_numpy(dist_path)

        this_mse = mse(clean, dist)
        this_psnr = float(peak_signal_noise_ratio(clean, dist, data_range=1.0))
        this_ssim = float(structural_similarity(clean, dist, channel_axis=2, data_range=1.0))
        this_lpips = lpips_score(clean, dist, lpips_metric, device)
        rows.append(
            {
                "image": clean_path.name,
                "mse": this_mse,
                "psnr": this_psnr,
                "ssim": this_ssim,
                "lpips": this_lpips,
            }
        )

    if not rows:
        raise RuntimeError("No matched clean/distorted image pairs found.")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["image", "mse", "psnr", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(rows)

        mean_row = {
            "image": "MEAN",
            "mse": float(np.mean([r["mse"] for r in rows])),
            "psnr": float(np.mean([r["psnr"] for r in rows])),
            "ssim": float(np.mean([r["ssim"] for r in rows])),
            "lpips": float(np.mean([r["lpips"] for r in rows])),
        }
        writer.writerow(mean_row)

    print(f"Wrote {len(rows)} rows + MEAN to {args.output_csv}")


if __name__ == "__main__":
    main()
