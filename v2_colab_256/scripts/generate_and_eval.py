"""
Generate curated 256x256 burger samples, 5x5 montage, latent interpolation video,
and plot FID / KID training curves from StyleGAN2-ADA training logs.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_dir", type=str, required=True, help="Path to stylegan2-ada-pytorch")
    p.add_argument("--run_dir", type=str, required=True, help="Path to specific training run dir")
    p.add_argument("--pkl", type=str, default="", help="Optional specific .pkl; defaults to best FID pkl")
    p.add_argument("--out_dir", type=str, default="./outputs_256", help="Output directory")
    p.add_argument("--trunc", type=float, default=0.6, help="Truncation psi (0.5-0.75)")
    return p.parse_args()


def find_best_pkl(run_dir: Path):
    fid_file = run_dir / "metric-fid50k_full.jsonl"
    best_pkl = None
    best_fid = float("inf")
    records = []
    if fid_file.exists():
        for line in fid_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            val = d["results"]["fid50k_full"]
            snap = d["snapshot_pkl"]
            records.append((snap, val))
            if val < best_fid and (run_dir / snap).exists():
                best_fid = val
                best_pkl = run_dir / snap
    if best_pkl is None:
        pkls = sorted(run_dir.glob("network-snapshot-*.pkl"))
        if not pkls:
            raise FileNotFoundError(f"No snapshots found in {run_dir}")
        best_pkl = pkls[-1]
    return best_pkl, best_fid, records


def plot_metrics(run_dir: Path, out_dir: Path):
    fid_file = run_dir / "metric-fid50k_full.jsonl"
    kid_file = run_dir / "metric-kid50k_full.jsonl"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    if fid_file.exists():
        fids = [json.loads(l)["results"]["fid50k_full"] for l in fid_file.read_text().splitlines() if l.strip()]
        axes[0].plot(range(len(fids)), fids, marker="o", color="#d9534f", linewidth=2)
        axes[0].set_title(f"FID50k (Best: {min(fids):.2f})")
        axes[0].set_xlabel("Evaluation Step")
        axes[0].set_ylabel("FID (lower is better)")
        axes[0].grid(True, alpha=0.3)

    if kid_file.exists():
        kids = [json.loads(l)["results"]["kid50k_full"] for l in kid_file.read_text().splitlines() if l.strip()]
        axes[1].plot(range(len(kids)), kids, marker="s", color="#0275d8", linewidth=2)
        axes[1].set_title(f"KID50k (Best: {min(kids):.4f})")
        axes[1].set_xlabel("Evaluation Step")
        axes[1].set_ylabel("KID (lower is better)")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "fid_kid_curve_v2.png")
    plt.close()


def main():
    args = parse_args()
    repo_dir = Path(args.repo_dir)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo_dir))
    import dnnlib
    import legacy

    if args.pkl:
        pkl_path = Path(args.pkl)
        best_fid = None
    else:
        pkl_path, best_fid, _ = find_best_pkl(run_dir)
    print(f"Using model: {pkl_path} (FID={best_fid})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with dnnlib.util.open_url(str(pkl_path)) as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(device)

    # 1. Generate 25 images + 5x5 montage
    imgs_dir = out_dir / "final_burgers_256"
    imgs_dir.mkdir(exist_ok=True)
    rng = np.random.RandomState(42)
    z = torch.from_numpy(rng.randn(25, G.z_dim)).to(device)
    c = None
    with torch.no_grad():
        out = G(z, c, truncation_psi=args.trunc, noise_mode="const")
        out = (out.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()

    montage = Image.new("RGB", (256 * 5, 256 * 5))
    for idx in range(25):
        im = Image.fromarray(out[idx], "RGB")
        im.save(imgs_dir / f"y{idx+1}.png")
        r, col = divmod(idx, 5)
        montage.paste(im, (col * 256, r * 256))
    montage.save(imgs_dir / "montage_5x5_256.png")

    # 2. Latent space interpolation GIF (8 keyframes x 12 steps = 96 frames)
    kf = torch.from_numpy(np.random.RandomState(123).randn(8, G.z_dim)).to(device)
    frames = []
    steps = 12
    with torch.no_grad():
        for i in range(len(kf)):
            z1, z2 = kf[i], kf[(i + 1) % len(kf)]
            for s in range(steps):
                t = s / steps
                zt = (1 - t) * z1 + t * z2
                img = G(zt.unsqueeze(0), None, truncation_psi=args.trunc, noise_mode="const")
                img = (img[0].permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
                frames.append(Image.fromarray(img, "RGB"))
    frames[0].save(
        out_dir / "burger_interpolation_256.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )

    # 3. Plot FID/KID curves
    plot_metrics(run_dir, out_dir)
    print(f"All outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
