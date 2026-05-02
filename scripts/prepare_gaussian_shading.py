from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


REPO_URL = "https://github.com/bsmhmmlf/Gaussian-Shading.git"


def run_cmd(args: list[str], cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=str(cwd) if cwd else None, check=True)


def clone_if_missing(repo_dir: Path) -> None:
    if repo_dir.exists():
        print(f"Repository already exists at {repo_dir}")
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {REPO_URL} into {repo_dir}")
    run_cmd(["git", "clone", REPO_URL, str(repo_dir)])


def patch_requirements(repo_dir: Path) -> None:
    req_path = repo_dir / "requirements.txt"
    content = req_path.read_text(encoding="utf-8").splitlines()
    new_lines: list[str] = []
    for line in content:
        stripped = line.strip()
        if stripped.startswith("scipy=="):
            new_lines.append("scipy==1.10.1")
        elif stripped == "skimage==0.0":
            continue
        elif stripped.startswith("horovod=="):
            # Horovod does not install cleanly on standard Windows setups and is not
            # required for single-machine Gaussian-Shading runs.
            continue
        elif stripped.startswith("transformers=="):
            new_lines.append("transformers==4.25.1")
        elif stripped == "transformers":
            new_lines.append("transformers==4.25.1")
        elif stripped.startswith("torch=="):
            # Keep torch/torchvision on a matching, modern pair so CUDA wheels are available.
            new_lines.append("torch==2.5.1")
        elif stripped.startswith("torchvision=="):
            new_lines.append("torchvision==0.20.1")
        else:
            new_lines.append(line)
    req_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"Patched requirements at {req_path}")


def patch_fp16_refs(file_path: Path) -> None:
    if not file_path.exists():
        print(f"Skip missing file: {file_path}")
        return
    content = file_path.read_text(encoding="utf-8")
    content = re.sub(r"torch_dtype\s*=\s*torch\.float16\s*,?", "", content)
    content = re.sub(r"revision\s*=\s*['\"]fp16['\"]\s*,?", "", content)
    file_path.write_text(content, encoding="utf-8")
    print(f"Patched fp16 args in {file_path}")


def patch_watermark_dtype(file_path: Path) -> None:
    if not file_path.exists():
        print(f"Skip missing file: {file_path}")
        return
    content = file_path.read_text(encoding="utf-8")
    content = content.replace(".half()", ".float()")
    file_path.write_text(content, encoding="utf-8")
    print(f"Patched watermark dtype in {file_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Gaussian-Shading repository.")
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("external") / "Gaussian-Shading",
        help="Path where Gaussian-Shading repository exists or should be cloned.",
    )
    args = parser.parse_args()

    repo_dir = args.repo_dir.resolve()
    clone_if_missing(repo_dir)
    patch_requirements(repo_dir)
    patch_fp16_refs(repo_dir / "inverse_stable_diffusion.py")
    patch_fp16_refs(repo_dir / "modified_stable_diffusion.py")
    patch_fp16_refs(repo_dir / "run_gaussian_shading.py")
    patch_watermark_dtype(repo_dir / "watermark.py")
    print("Preparation complete.")


if __name__ == "__main__":
    main()
