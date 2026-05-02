from __future__ import annotations
#feature
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import DPMSolverMultistepScheduler
from PIL import Image
import transformers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from waves_benchmark_common import run_waves_benchmark  # noqa: E402

GAUSSIAN_SHADING_REPO = Path(__file__).resolve().parent / "external" / "Gaussian-Shading"
if str(GAUSSIAN_SHADING_REPO) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_SHADING_REPO))

# Upstream code imports CLIPFeatureExtractor, which is renamed in newer transformers.
if not hasattr(transformers, "CLIPFeatureExtractor") and hasattr(transformers, "CLIPImageProcessor"):
    transformers.CLIPFeatureExtractor = transformers.CLIPImageProcessor

from image_utils import set_random_seed, transform_img  # type: ignore[import-not-found] # noqa: E402
from inverse_stable_diffusion import InversableStableDiffusionPipeline  # type: ignore[import-not-found] # noqa: E402
from optim_utils import get_dataset  # type: ignore[import-not-found] # noqa: E402
from watermark import Gaussian_Shading, Gaussian_Shading_chacha  # type: ignore[import-not-found] # noqa: E402


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def similarity(original_mark: np.ndarray, extracted_mark: np.ndarray) -> float:
    denom = np.linalg.norm(extracted_mark)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(original_mark, extracted_mark) / denom)


def aggregate_runs(per_run_dirs: list[Path], out_dir: Path) -> None:
    leaderboards: list[pd.DataFrame] = []
    per_strength: list[pd.DataFrame] = []

    for run_dir in per_run_dirs:
        lb = pd.read_csv(run_dir / "waves_gaussian_shading_leaderboard.csv")
        ps = pd.read_csv(run_dir / "waves_gaussian_shading_per_strength.csv")
        leaderboards.append(lb)
        per_strength.append(ps)

    lb_all = pd.concat(leaderboards, ignore_index=True)
    ps_all = pd.concat(per_strength, ignore_index=True)

    lb_grouped = (
        lb_all.groupby(["Attack", "attack_key"], as_index=False)[["Q@0.7P", "Q@0.4P", "Avg P", "Avg Q"]]
        .mean()
        .sort_values(by="Avg P", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    lb_grouped.insert(1, "Rank", np.arange(1, len(lb_grouped) + 1))
    lb_grouped = lb_grouped[["Attack", "Rank", "Q@0.7P", "Q@0.4P", "Avg P", "Avg Q", "attack_key"]]

    ps_grouped = (
        ps_all.groupby(["attack_key", "attack_label", "strength"], as_index=False)[["P", "Q", "raw_similarity"]]
        .mean()
        .sort_values(by=["attack_key", "strength"], kind="stable")
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    lb_grouped.to_csv(out_dir / "waves_gaussian_shading_leaderboard.csv", index=False)
    ps_grouped.to_csv(out_dir / "waves_gaussian_shading_per_strength.csv", index=False)


def build_pipe(model_path: str):
    scheduler = DPMSolverMultistepScheduler.from_pretrained(model_path, subfolder="scheduler")
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        model_path,
        scheduler=scheduler,
    )
    pipe.safety_checker = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    return pipe, device


def main() -> None:
    out_dir = Path(os.getenv("WAVES_GS_OUT_DIR", "outputs_waves_gaussian_shading"))
    runs = int(os.getenv("WAVES_GS_RUNS", "10"))
    model_path = os.getenv("WAVES_GS_MODEL_PATH", "sd2-community/stable-diffusion-2-1-base")
    dataset_path = os.getenv("WAVES_GS_DATASET_PATH", "Gustavosta/Stable-Diffusion-Prompts")
    image_length = int(os.getenv("WAVES_GS_IMAGE_LENGTH", "512"))
    guidance_scale = float(os.getenv("WAVES_GS_GUIDANCE_SCALE", "7.5"))
    num_inference_steps = int(os.getenv("WAVES_GS_NUM_INFERENCE_STEPS", "50"))
    num_inversion_steps = int(os.getenv("WAVES_GS_NUM_INVERSION_STEPS", str(num_inference_steps)))
    fpr = float(os.getenv("WAVES_GS_FPR", "0.000001"))
    channel_copy = int(os.getenv("WAVES_GS_CHANNEL_COPY", "1"))
    hw_copy = int(os.getenv("WAVES_GS_HW_COPY", "8"))
    user_number = int(os.getenv("WAVES_GS_USER_NUMBER", "1000000"))
    use_chacha = os.getenv("WAVES_GS_CHACHA", "1") not in {"0", "false", "False"}
    seed = int(os.getenv("WAVES_GS_SEED", "42"))
    strengths = [float(s.strip()) for s in os.getenv("WAVES_GS_STRENGTHS", "0.2,0.4,0.6,0.8,1.0").split(",")]
    waves_root = Path(os.getenv("WAVES_ROOT", str(PROJECT_ROOT / "dct" / "WAVES")))

    excluded = {
        "adv_cls_wm1_wm2_0.04_200_warm",
        "kl_vae",
        "4x_regen_kl_vae",
    }

    pipe, device = build_pipe(model_path)
    tester_prompt = ""
    text_embeddings = pipe.get_text_embedding(tester_prompt)
    args_namespace = type("Args", (), {"dataset_path": dataset_path, "dataset": dataset_path})()
    dataset, prompt_key = get_dataset(args_namespace)

    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_root = out_dir / "_per_run"
    per_run_root.mkdir(parents=True, exist_ok=True)
    per_run_dirs: list[Path] = []

    print(f"Starting Gaussian Shading WAVES benchmark with {runs} runs...")
    for run_idx in range(1, runs + 1):
        run_seed = seed + run_idx - 1
        prompt = dataset[(run_idx - 1) % len(dataset)][prompt_key]
        set_random_seed(run_seed)
        watermark = (
            Gaussian_Shading_chacha(channel_copy, hw_copy, fpr, user_number)
            if use_chacha
            else Gaussian_Shading(channel_copy, hw_copy, fpr, user_number)
        )
        init_latents = watermark.create_watermark_and_return_w()
        outputs = pipe(
            prompt,
            num_images_per_prompt=1,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            height=image_length,
            width=image_length,
            latents=init_latents,
        )
        watermarked_rgb = np.asarray(outputs.images[0].convert("RGB"), dtype=np.float64)
        watermarked_gray = np.asarray(outputs.images[0].convert("L"), dtype=np.float64)

        def score_fn(candidate: np.ndarray) -> float:
            candidate_rgb = np.stack([to_uint8(candidate)] * 3, axis=-1)
            image_tensor = transform_img(Image.fromarray(candidate_rgb)).unsqueeze(0).to(text_embeddings.dtype).to(device)
            image_latents = pipe.get_image_latents(image_tensor, sample=False)
            reversed_latents = pipe.forward_diffusion(
                latents=image_latents,
                text_embeddings=text_embeddings,
                guidance_scale=1,
                num_inference_steps=num_inversion_steps,
            )
            acc_metric = watermark.eval_watermark(reversed_latents)
            return float(acc_metric)

        run_dir = per_run_root / f"run_{run_idx:02d}"
        per_run_dirs.append(run_dir)
        print(f"[{run_idx}/{runs}] seed={run_seed} prompt={prompt[:60]!r} -> {run_dir}")
        run_waves_benchmark(
            original=watermarked_gray,
            watermarked=watermarked_gray,
            score_fn=score_fn,
            strengths=strengths,
            out_dir=run_dir,
            output_prefix="waves_gaussian_shading",
            waves_root=waves_root,
            mode_name="WAVES-style Gaussian Shading benchmark",
            excluded_attacks=excluded,
            parameters={
                "model_path": model_path,
                "dataset_path": dataset_path,
                "runs": runs,
                "run_index": run_idx,
                "seed": run_seed,
                "prompt": prompt,
                "image_length": image_length,
                "guidance_scale": guidance_scale,
                "num_inference_steps": num_inference_steps,
                "num_inversion_steps": num_inversion_steps,
                "fpr": fpr,
                "channel_copy": channel_copy,
                "hw_copy": hw_copy,
                "user_number": user_number,
                "chacha": use_chacha,
                "strengths": strengths,
            },
            notes=[
                "Uses upstream Gaussian Shading generation + inversion detector (latent-domain).",
                "Each run uses a fresh seeded watermark and dataset prompt.",
                "Attacks are applied in image domain using WAVES operators before inversion.",
                "This run contributes to multi-run averaging for final leaderboard outputs.",
            ],
        )
        print(f"[{run_idx}/{runs}] completed")

    aggregate_runs(per_run_dirs, out_dir)
    print(f"Done. Leaderboard: {out_dir / 'waves_gaussian_shading_leaderboard.csv'}")


if __name__ == "__main__":
    main()
