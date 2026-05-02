from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import DPMSolverMultistepScheduler
from PIL import Image, ImageEnhance, ImageFilter
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
GAUSSIAN_SHADING_REPO = HERE / "external" / "Gaussian-Shading"
if str(GAUSSIAN_SHADING_REPO) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_SHADING_REPO))

from image_utils import set_random_seed, transform_img  # type: ignore[import-not-found] # noqa: E402
from inverse_stable_diffusion import InversableStableDiffusionPipeline  # type: ignore[import-not-found] # noqa: E402
from optim_utils import get_dataset  # type: ignore[import-not-found] # noqa: E402
from watermark import Gaussian_Shading, Gaussian_Shading_chacha  # type: ignore[import-not-found] # noqa: E402


ATTACK_NAMES = {
    "distortion_single_rotation": "Dist-Rotation",
    "distortion_single_resizedcrop": "Dist-RCrop",
    "distortion_single_erasing": "Dist-Erase",
    "distortion_single_brightness": "Dist-Bright",
    "distortion_single_contrast": "Dist-Contrast",
    "distortion_single_blurring": "Dist-Blur",
    "distortion_single_noise": "Dist-Noise",
    "distortion_single_jpeg": "Dist-JPEG",
    "distortion_combo_geometric": "Dist-Com-Geo",
    "distortion_combo_photometric": "Dist-Com-Photo",
    "distortion_combo_degradation": "Dist-Com-Deg",
    "distortion_combo_all": "Dist-Com-All",
    "regen_diffusion": "Regen-Diffusion",
    "regen_diffusion_prompt": "Regen-Diffusion&P",
    "regen_vae": "Regen-VAE",
    "kl_vae": "Regen-KLVAE",
    "2x_regen": "Regen-2xDiffusion",
    "4x_regen": "Regen-4xDiffusion",
    "4x_regen_bmshj": "Regen-4xVAE",
    "4x_regen_kl_vae": "Regen-4xKLVAE",
    "adv_emb_resnet18_untg": "AdvEmb-RN18",
    "adv_emb_clip_untg_alphaRatio_0.05_step_200": "AdvEmb-CLIP",
    "adv_emb_same_vae_untg": "AdvEmb-KLVAE8",
    "adv_emb_klf16_vae_untg": "AdvEmb-KLVAE16",
    "adv_emb_sdxl_vae_untg": "AdvEmb-SdxlVAE",
    "adv_cls_unwm_wm_0.01_50_warm_train3k": "AdvCls-UnWM-WM",
    "adv_cls_real_wm_0.01_50_warm": "AdvCls-Real-WM",
    "adv_cls_wm1_wm2_0.01_50_warm": "AdvCls-WM1-WM2",
    "adv_cls_wm1_wm2_0.04_200_warm": "abandon",
}


@dataclass
class AttackSummary:
    attack_key: str
    attack_label: str
    q_at_07p: float
    q_at_04p: float
    avg_p: float
    avg_q: float
    rank: int = 0


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def to_pil_gray(img: np.ndarray) -> Image.Image:
    return Image.fromarray(to_uint8(img)).convert("L")


def to_np_gray(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("L"), dtype=np.float64)


def attack_jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    pil = to_pil_gray(img)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    out = Image.open(buf).convert("L")
    return np.array(out, dtype=np.float64)


def ssim_gray(a: np.ndarray, b: np.ndarray, max_val: float = 255.0) -> float:
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    mu_a = gaussian_filter(a, sigma=1.5)
    mu_b = gaussian_filter(b, sigma=1.5)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a_sq = gaussian_filter(a * a, sigma=1.5) - mu_a_sq
    sigma_b_sq = gaussian_filter(b * b, sigma=1.5) - mu_b_sq
    sigma_ab = gaussian_filter(a * b, sigma=1.5) - mu_ab
    num = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    den = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    return float(np.mean(num / (den + 1e-12)))


def _resize_to_shape(img: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    h, w = target_shape
    return np.array(to_pil_gray(img).resize((w, h), Image.Resampling.BICUBIC), dtype=np.float64)


def _single_distortion(img: np.ndarray, distortion_type: str, strength: float) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    pil = to_pil_gray(img)
    w, h = pil.size
    if distortion_type == "rotation":
        angle = strength * 25.0
        return to_np_gray(pil.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False))
    if distortion_type == "resizedcrop":
        crop_ratio = 1.0 - 0.35 * strength
        cw, ch = max(1, int(w * crop_ratio)), max(1, int(h * crop_ratio))
        left = (w - cw) // 2
        top = (h - ch) // 2
        cropped = pil.crop((left, top, left + cw, top + ch))
        return to_np_gray(cropped.resize((w, h), Image.Resampling.BICUBIC))
    if distortion_type == "erasing":
        arr = np.array(pil, dtype=np.float64)
        bw, bh = max(1, int(w * 0.25 * strength)), max(1, int(h * 0.25 * strength))
        left = (w - bw) // 2
        top = (h - bh) // 2
        arr[top : top + bh, left : left + bw] = 0
        return arr
    if distortion_type == "brightness":
        factor = 1.0 + 0.8 * strength
        return to_np_gray(ImageEnhance.Brightness(pil).enhance(factor))
    if distortion_type == "contrast":
        factor = 1.0 + 0.9 * strength
        return to_np_gray(ImageEnhance.Contrast(pil).enhance(factor))
    if distortion_type == "blurring":
        return to_np_gray(pil.filter(ImageFilter.GaussianBlur(radius=0.4 + 2.0 * strength)))
    if distortion_type == "noise":
        arr = np.array(pil, dtype=np.float64)
        sigma = 8.0 + 20.0 * strength
        return np.clip(arr + np.random.default_rng(123).normal(0.0, sigma, arr.shape), 0, 255)
    if distortion_type == "compression":
        q = int(np.clip(95 - 80 * strength, 10, 95))
        return attack_jpeg(img, quality=q)
    raise ValueError(f"Unknown distortion type: {distortion_type}")


def _combo_distortion(img: np.ndarray, combo: list[tuple[str, float]], global_strength: float) -> np.ndarray:
    out = img.copy()
    for dtype, weight in combo:
        out = _single_distortion(out, dtype, min(1.0, max(0.0, global_strength * weight)))
    return out


def _approx_regen(img: np.ndarray, strength: float, rounds: int, prompt: bool = False) -> np.ndarray:
    out = img.copy()
    quality = int(np.clip(90 - strength * 70, 10, 95))
    blur_radius = float(strength * (1.5 if prompt else 1.0))
    noise_sigma = float(strength * (10.0 if prompt else 7.0))
    for _ in range(rounds):
        out = attack_jpeg(out, quality=quality)
        out = np.array(to_pil_gray(out).filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float64)
        noise = np.random.default_rng(123).normal(0.0, noise_sigma, out.shape)
        out = np.clip(out + noise, 0, 255)
    return out


def _approx_adv(img: np.ndarray, strength: float, mode: str) -> np.ndarray:
    out = img.copy()
    rng = np.random.default_rng(777)
    if mode.startswith("adv_emb"):
        sigma = 3.0 + strength * 10.0
        high = out - np.array(to_pil_gray(out).filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float64)
        out = np.clip(out + 0.55 * high + rng.normal(0, sigma, out.shape), 0, 255)
    else:
        sigma = 4.0 + strength * 12.0
        local = np.array(
            to_pil_gray(out).filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3)),
            dtype=np.float64,
        )
        out = np.clip(0.7 * out + 0.3 * local + rng.normal(0, sigma, out.shape), 0, 255)
    return out


def attack_fn(attack_name: str):
    if attack_name == "distortion_single_rotation":
        return lambda img, s: _single_distortion(img, "rotation", s)
    if attack_name == "distortion_single_resizedcrop":
        return lambda img, s: _single_distortion(img, "resizedcrop", s)
    if attack_name == "distortion_single_erasing":
        return lambda img, s: _single_distortion(img, "erasing", s)
    if attack_name == "distortion_single_brightness":
        return lambda img, s: _single_distortion(img, "brightness", s)
    if attack_name == "distortion_single_contrast":
        return lambda img, s: _single_distortion(img, "contrast", s)
    if attack_name == "distortion_single_blurring":
        return lambda img, s: _single_distortion(img, "blurring", s)
    if attack_name == "distortion_single_noise":
        return lambda img, s: _single_distortion(img, "noise", s)
    if attack_name == "distortion_single_jpeg":
        return lambda img, s: _single_distortion(img, "compression", s)
    if attack_name == "distortion_combo_geometric":
        return lambda img, s: _combo_distortion(img, [("rotation", 1.0), ("resizedcrop", 1.0), ("erasing", 1.0)], s)
    if attack_name == "distortion_combo_photometric":
        return lambda img, s: _combo_distortion(img, [("brightness", 1.0), ("contrast", 1.0)], s)
    if attack_name == "distortion_combo_degradation":
        return lambda img, s: _combo_distortion(img, [("blurring", 1.0), ("noise", 1.0), ("compression", 1.0)], s)
    if attack_name == "distortion_combo_all":
        return lambda img, s: _combo_distortion(
            img,
            [
                ("rotation", 1.0),
                ("resizedcrop", 1.0),
                ("erasing", 0.8),
                ("brightness", 0.7),
                ("contrast", 0.7),
                ("blurring", 0.8),
                ("noise", 0.8),
                ("compression", 0.8),
            ],
            s,
        )
    if attack_name in {"regen_diffusion", "regen_diffusion_prompt"}:
        return lambda img, s: _approx_regen(img, s, rounds=1, prompt=(attack_name == "regen_diffusion_prompt"))
    if attack_name in {"regen_vae", "kl_vae"}:
        return lambda img, s: _approx_regen(img, s, rounds=1, prompt=False)
    if attack_name == "2x_regen":
        return lambda img, s: _approx_regen(img, s, rounds=2, prompt=False)
    if attack_name in {"4x_regen", "4x_regen_bmshj", "4x_regen_kl_vae"}:
        return lambda img, s: _approx_regen(img, s, rounds=4, prompt=False)
    if attack_name.startswith("adv_emb"):
        return lambda img, s: _approx_adv(img, s, mode="adv_emb")
    if attack_name.startswith("adv_cls"):
        return lambda img, s: _approx_adv(img, s, mode="adv_cls")
    raise ValueError(f"Unsupported attack name: {attack_name}")


def q_at_threshold(p_values: list[float], q_values: list[float], threshold: float) -> float:
    candidates = [q for p, q in zip(p_values, q_values) if p >= threshold]
    return float(max(candidates)) if candidates else float("-inf")


def run_benchmark_local(
    *,
    original: np.ndarray,
    watermarked: np.ndarray,
    score_fn,
    strengths: list[float],
    out_dir: Path,
    output_prefix: str,
    excluded_attacks: set[str] | None = None,
    parameters: dict[str, object] | None = None,
    notes: list[str] | None = None,
) -> None:
    excluded = excluded_attacks or set()
    selected_attacks = [k for k in ATTACK_NAMES.keys() if k not in excluded]
    if len(selected_attacks) != 26:
        raise RuntimeError(f"Expected 26 attacks, got {len(selected_attacks)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    clean_score = float(score_fn(watermarked))
    if clean_score <= 0:
        raise RuntimeError(f"Invalid clean score ({clean_score}); score must be positive on clean image.")

    per_strength_rows: list[dict[str, object]] = []
    summaries: list[AttackSummary] = []

    for attack_key in selected_attacks:
        fn = attack_fn(attack_key)
        p_values: list[float] = []
        q_values: list[float] = []
        for strength in strengths:
            attacked = _resize_to_shape(fn(watermarked, strength), original.shape)
            score = float(score_fn(attacked))
            p = float(np.clip(score / clean_score, 0.0, 1.0))
            q = float(np.clip(ssim_gray(original, attacked), 0.0, 1.0))
            p_values.append(p)
            q_values.append(q)
            per_strength_rows.append(
                {
                    "attack_key": attack_key,
                    "attack_label": ATTACK_NAMES[attack_key],
                    "strength": strength,
                    "P": p,
                    "Q": q,
                    "raw_similarity": score,
                }
            )
        summaries.append(
            AttackSummary(
                attack_key=attack_key,
                attack_label=ATTACK_NAMES[attack_key],
                q_at_07p=q_at_threshold(p_values, q_values, threshold=0.7),
                q_at_04p=q_at_threshold(p_values, q_values, threshold=0.4),
                avg_p=float(np.mean(p_values)),
                avg_q=float(np.mean(q_values)),
            )
        )

    summaries.sort(key=lambda x: x.avg_p, reverse=True)
    for i, summary in enumerate(summaries, start=1):
        summary.rank = i

    leaderboard_df = pd.DataFrame(
        [
            {
                "Attack": s.attack_label,
                "Rank": s.rank,
                "Q@0.7P": s.q_at_07p,
                "Q@0.4P": s.q_at_04p,
                "Avg P": s.avg_p,
                "Avg Q": s.avg_q,
                "attack_key": s.attack_key,
            }
            for s in summaries
        ]
    )
    strength_df = pd.DataFrame(per_strength_rows)
    leaderboard_csv = out_dir / f"{output_prefix}_leaderboard.csv"
    strengths_csv = out_dir / f"{output_prefix}_per_strength.csv"
    report_json = out_dir / f"{output_prefix}_report.json"
    leaderboard_df.to_csv(leaderboard_csv, index=False)
    strength_df.to_csv(strengths_csv, index=False)
    report = {
        "mode": "WAVES-style Gaussian Shading benchmark (standalone)",
        "clean_similarity": clean_score,
        "num_attacks": len(selected_attacks),
        "excluded_attacks": sorted(list(excluded)),
        "parameters": parameters or {},
        "outputs": {"leaderboard_csv": str(leaderboard_csv), "per_strength_csv": str(strengths_csv)},
        "notes": notes or [],
    }
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def aggregate_runs(per_run_dirs: list[Path], out_dir: Path) -> None:
    leaderboards: list[pd.DataFrame] = []
    per_strength: list[pd.DataFrame] = []
    for run_dir in per_run_dirs:
        leaderboards.append(pd.read_csv(run_dir / "waves_gaussian_shading_leaderboard.csv"))
        per_strength.append(pd.read_csv(run_dir / "waves_gaussian_shading_per_strength.csv"))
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
    pipe = InversableStableDiffusionPipeline.from_pretrained(model_path, scheduler=scheduler)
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

    excluded = {"adv_cls_wm1_wm2_0.04_200_warm", "kl_vae", "4x_regen_kl_vae"}

    pipe, device = build_pipe(model_path)
    text_embeddings = pipe.get_text_embedding("")
    args_namespace = type("Args", (), {"dataset_path": dataset_path, "dataset": dataset_path})()
    dataset, prompt_key = get_dataset(args_namespace)

    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_root = out_dir / "_per_run"
    per_run_root.mkdir(parents=True, exist_ok=True)
    per_run_dirs: list[Path] = []

    print(f"Starting standalone Gaussian Shading WAVES benchmark with {runs} runs...")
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
            return float(watermark.eval_watermark(reversed_latents))

        run_dir = per_run_root / f"run_{run_idx:02d}"
        per_run_dirs.append(run_dir)
        print(f"[{run_idx}/{runs}] seed={run_seed} prompt={prompt[:60]!r} -> {run_dir}")
        run_benchmark_local(
            original=watermarked_gray,
            watermarked=watermarked_gray,
            score_fn=score_fn,
            strengths=strengths,
            out_dir=run_dir,
            output_prefix="waves_gaussian_shading",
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
                "Standalone benchmark implementation: no dependency on repository-level waves_benchmark_common.py",
                "Uses upstream Gaussian Shading generation + inversion detector.",
                "WAVES-like attack suite implemented locally in this file.",
            ],
        )
        print(f"[{run_idx}/{runs}] completed")

    aggregate_runs(per_run_dirs, out_dir)
    print(f"Done. Leaderboard: {out_dir / 'waves_gaussian_shading_leaderboard.csv'}")


if __name__ == "__main__":
    main()
