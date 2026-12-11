"""
StyleGAN2-ADA (256x256) Training Launcher for Google Colab.
- Clones & patches NVlabs/stylegan2-ada-pytorch for PyTorch 2.x + CUDA 12.x.
- Converts dataset_256/ into StyleGAN2-ADA zip format.
- Launches transfer learning from NVIDIA pretrained 256x256 checkpoint
  (ffhq-res256-mirror-paper256-noaug.pkl) with ADA + xflip enabled.
- Tracks FID50k and KID50k metrics.
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path


PRETRAINED_256_URL = (
    "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/"
    "transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl"
)


def run(cmd: str, cwd: str = None):
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def patch_stylegan2_for_torch2(repo_dir: Path):
    """Apply minimal PyTorch 2.x / NumPy 2.x / Pillow 10+ compatibility patches."""
    for py_file in repo_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        new_text = (
            text.replace("np.float_", "np.float64")
            .replace("np.int_", "np.int64")
            .replace("PIL.Image.ANTIALIAS", "PIL.Image.Resampling.LANCZOS")
            .replace("Image.ANTIALIAS", "Image.Resampling.LANCZOS")
            .replace("super().__init__(dataset)", "super().__init__()")
        )
        if py_file.name in ("conv2d_gradfix.py", "grid_sample_gradfix.py"):
            new_text = new_text.replace("warnings.warn(", "pass # warnings.warn(")
        if py_file.name == "custom_ops.py":
            new_text = new_text.replace(
                "torch.utils.cpp_extension.load(",
                "module = torch.utils.cpp_extension.load(",
            ).replace(
                "module = importlib.import_module(module_name)",
                "pass # module already returned by load()",
            )
        if new_text != text:
            py_file.write_text(new_text, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True, help="Directory with 256x256 PNGs")
    p.add_argument("--work_dir", type=str, default="/content/stylegan2_work", help="Working dir")
    p.add_argument("--kimg", type=int, default=1000, help="Total training kimg (1000 kimg ~ 2-3h on A100/L4)")
    p.add_argument("--snap", type=int, default=10, help="Snapshot & FID/KID eval interval (ticks)")
    p.add_argument("--batch", type=int, default=32, help="Batch size (32 for 24GB/40GB GPU)")
    p.add_argument("--gamma", type=float, default=1.0, help="R1 regularization weight (1.0 works well for 256x256)")
    p.add_argument("--resume", type=str, default="auto", help="'auto' for latest pkl, 'pretrained', or path")
    args = p.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = work_dir / "stylegan2-ada-pytorch"

    if not repo_dir.exists():
        run(f"git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git {repo_dir}")
    patch_stylegan2_for_torch2(repo_dir)

    dataset_zip = work_dir / "burger_256.zip"
    if not dataset_zip.exists():
        run(f"{sys.executable} dataset_tool.py --source={args.data_dir} --dest={dataset_zip}", cwd=str(repo_dir))

    pretrained_pkl = work_dir / "ffhq256.pkl"
    if not pretrained_pkl.exists():
        run(f"wget -q -O {pretrained_pkl} {PRETRAINED_256_URL}")

    out_runs = work_dir / "training-runs"
    out_runs.mkdir(exist_ok=True)

    resume_arg = str(pretrained_pkl)
    if args.resume == "auto":
        existing_pkls = sorted(glob.glob(str(out_runs / "**" / "network-snapshot-*.pkl"), recursive=True))
        if existing_pkls:
            resume_arg = existing_pkls[-1]
            print(f"[Resume] Found existing snapshot: {resume_arg}")
        else:
            print(f"[Transfer] Starting from pretrained 256x256: {resume_arg}")
    elif args.resume != "pretrained":
        resume_arg = args.resume

    train_cmd = (
        f"{sys.executable} train.py "
        f"--outdir={out_runs} "
        f"--data={dataset_zip} "
        f"--gpus=1 "
        f"--cfg=paper256 "
        f"--mirror=1 "
        f"--aug=ada "
        f"--target=0.6 "
        f"--kimg={args.kimg} "
        f"--snap={args.snap} "
        f"--batch={args.batch} "
        f"--gamma={args.gamma} "
        f"--metrics=fid50k_full,kid50k_full "
        f"--resume={resume_arg}"
    )
    run(train_cmd, cwd=str(repo_dir))


if __name__ == "__main__":
    main()
