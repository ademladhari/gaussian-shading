# Gaussian Shading Script Workflow

This project converts the notebook flow into reproducible scripts with a `uv` virtual environment.

## What is included

- `run.ps1`: one-command setup + execution on Windows PowerShell
- `scripts/prepare_gaussian_shading.py`: clones and patches upstream Gaussian-Shading
- `scripts/run_experiment.py`: runs experiment and stores logs/configs in `results/`

## Prerequisites

- [uv](https://docs.astral.sh/uv/) installed
- Git installed
- Hugging Face access for `sd2-community/stable-diffusion-2-1-base`

## First run

1. Authenticate with Hugging Face in your shell:
   - `huggingface-cli login`
2. Run from this folder:
   - `./run.ps1`

## Example custom run

```powershell
./run.ps1 -Num 100 -JpegRatio 25 -ModelPath "sd2-community/stable-diffusion-2-1-base"
```

Results are stored under `results/run_YYYYMMDD_HHMMSS/` with:

- `run.log`: full command output
- `run_config.json`: exact runtime parameters

## Image quality metrics (PSNR / MSE / SSIM / LPIPS)

Run experiment with saved image pairs:

```powershell
.venv/Scripts/python.exe scripts/run_experiment.py --repo-dir external/Gaussian-Shading --results-dir results --num 20 --jpeg-ratio 25 --save-images
```

Then compute metrics for that run folder:

```powershell
.venv/Scripts/python.exe -m uv pip install --python .venv/Scripts/python.exe scikit-image lpips
.venv/Scripts/python.exe scripts/compute_metrics.py --clean-dir results/<run_id>/upstream_output/clean --distorted-dir results/<run_id>/upstream_output/distorted --output-csv results/<run_id>/quality_metrics.csv
```
