from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
from pathlib import Path


def run_and_capture(command: list[str], cwd: Path, log_file: Path) -> int:
    with log_file.open("w", encoding="utf-8") as log:
        log.write(f"$ {' '.join(shlex.quote(part) for part in command)}\n\n")
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        process.wait()
        log.write(f"\n[exit_code] {process.returncode}\n")
        return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gaussian-Shading and persist results.")
    parser.add_argument("--repo-dir", type=Path, default=Path("external") / "Gaussian-Shading")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--fpr", type=float, default=0.000001)
    parser.add_argument("--channel-copy", type=int, default=1)
    parser.add_argument("--hw-copy", type=int, default=8)
    parser.add_argument("--jpeg-ratio", type=int, default=25)
    parser.add_argument("--num", type=int, default=50)
    parser.add_argument("--model-path", type=str, default="sd2-community/stable-diffusion-2-1-base")
    parser.add_argument("--no-chacha", action="store_true")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()

    repo_dir = args.repo_dir.resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(f"Repository path not found: {repo_dir}")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.results_dir.resolve() / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "run_gaussian_shading.py",
        "--fpr",
        str(args.fpr),
        "--channel_copy",
        str(args.channel_copy),
        "--jpeg_ratio",
        str(args.jpeg_ratio),
        "--hw_copy",
        str(args.hw_copy),
        "--num",
        str(args.num),
        "--model_path",
        args.model_path,
        "--output_path",
        str((run_dir / "upstream_output").resolve()),
    ]
    if not args.no_chacha:
        command.append("--chacha")
    if args.save_images:
        command.append("--save_images")

    metadata = {
        "timestamp": timestamp,
        "repo_dir": str(repo_dir),
        "command": command,
    }
    (run_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    exit_code = run_and_capture(command, cwd=repo_dir, log_file=run_dir / "run.log")
    if exit_code != 0:
        raise SystemExit(exit_code)

    print(f"\nRun finished. Logs and metadata saved to: {run_dir}")


if __name__ == "__main__":
    main()
