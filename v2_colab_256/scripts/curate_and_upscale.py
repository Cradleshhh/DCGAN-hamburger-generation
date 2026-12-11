"""
Local Dual-Scored Curation (StyleGAN2 D-score + Structural Burger Completeness) + Real-ESRGAN 4x (256->1024).
1. Loads StyleGAN2-ADA G_ema and D from network-snapshot-000600.pkl on CUDA (RTX 4060).
2. Calibrates D-score distribution on 200 candidate samples (truncation_psi=0.55).
3. Generates candidates until 25 images pass ALL quality gates:
   - Discriminator score >= p82 of calibration distribution
   - Clean white-background border (border mean >= 242)
   - Centered foreground coverage (32% - 75% non-white pixels)
   - Golden-brown burger bun presence in upper-middle band & warm meat/bun richness
4. Saves 256x256 curated images + 5x5 montage.
5. Runs Real-ESRGAN (realesrgan-x4plus, -s 4) to upscale 256x256 -> 1024x1024.
6. Combines the 25 1024x1024 images into a 5120x5120 5x5 showcase montage
   (plus a 2560x2560 preview JPEG).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


DEFAULT_ESRGAN = r"D:\hamberger_datasets\realesrgan-ncnn-vulkan-20220424-windows\realesrgan-ncnn-vulkan.exe"


def patch_ops_for_local_inference(repo_dir: Path):
    """Disable custom CUDA plugins & silence PyTorch 2.x warnings for local Windows inference."""
    ops_dir = repo_dir / "torch_utils" / "ops"
    for name in ("conv2d_gradfix.py", "grid_sample_gradfix.py"):
        p = ops_dir / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "pass # warnings.warn(" not in txt:
                p.write_text(txt.replace("warnings.warn(", "pass # warnings.warn("), encoding="utf-8")
    for name in ("upfirdn2d.py", "bias_act.py"):
        p = ops_dir / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "return False # local_ref" not in txt:
                txt = txt.replace(
                    "def _init():",
                    "def _init():\n    return False # local_ref\ndef _orig_init():",
                )
                p.write_text(txt, encoding="utf-8")


def structural_quality(img_u8: np.ndarray):
    """Check border whiteness, foreground ratio, bun presence, middle-band sharpness & vibrancy."""
    h, w, _ = img_u8.shape
    m = 10
    border = np.mean([
        img_u8[:m, :, :].mean(),
        img_u8[-m:, :, :].mean(),
        img_u8[:, :m, :].mean(),
        img_u8[:, -m:, :].mean(),
    ])
    fg = (img_u8.min(axis=2) < 235)
    fg_ratio = float(fg.mean())

    top_band = img_u8[int(h * 0.15) : int(h * 0.45), int(w * 0.25) : int(w * 0.75), :].astype(np.int16)
    warm_bun = ((top_band[:, :, 0] - top_band[:, :, 1] > 12) & (top_band[:, :, 1] - top_band[:, :, 2] > 18) & (top_band[:, :, 0] > 115))
    bun_ratio = float(warm_bun.mean())

    bot_band = img_u8[int(h * 0.65) : int(h * 0.88), int(w * 0.25) : int(w * 0.75), :].astype(np.int16)
    warm_bot = ((bot_band[:, :, 0] - bot_band[:, :, 1] > 10) & (bot_band[:, :, 1] - bot_band[:, :, 2] > 15) & (bot_band[:, :, 0] > 105))
    bot_ratio = float(warm_bot.mean())

    # Middle filling band (rows 35%..72%, cols 20%..80%): sharpness & color vibrancy (rejects dark/mushy blobs)
    mid = img_u8[int(h * 0.35) : int(h * 0.72), int(w * 0.20) : int(w * 0.80), :].astype(np.float32)
    chroma = float(np.mean(mid.max(axis=2) - mid.min(axis=2)))
    gray = 0.299 * mid[:, :, 0] + 0.587 * mid[:, :, 1] + 0.114 * mid[:, :, 2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap))

    return float(border), fg_ratio, bun_ratio, bot_ratio, chroma, sharpness


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "stylegan2-ada-pytorch"))
    p.add_argument("--pkl", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "network-snapshot-000600.pkl"))
    p.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "results"))
    p.add_argument("--esrgan_exe", type=str, default=DEFAULT_ESRGAN)
    p.add_argument("--target_pass", type=int, default=25)
    p.add_argument("--trunc", type=float, default=0.50)
    p.add_argument("--calib_n", type=int, default=200)
    p.add_argument("--percentile", type=float, default=82.0, help="D-score percentile threshold from calibration")
    p.add_argument("--threshold", type=float, default=None, help="Optional explicit D-score threshold override")
    p.add_argument("--min_border", type=float, default=245.0, help="Minimum border whiteness (0-255)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main():
    args = parse_args()
    repo_dir = Path(args.repo_dir)
    out_dir = Path(args.out_dir)
    dir_256 = out_dir / "curated_256"
    dir_1024 = out_dir / "curated_1024"
    dir_256.mkdir(parents=True, exist_ok=True)
    dir_1024.mkdir(parents=True, exist_ok=True)

    patch_ops_for_local_inference(repo_dir)
    sys.path.insert(0, str(repo_dir))
    import dnnlib
    import legacy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.pkl} on {device}...")
    with dnnlib.util.open_url(str(args.pkl)) as f:
        nets = legacy.load_network_pkl(f)
        G = nets["G_ema"].to(device).eval()
        D = nets["D"].to(device).eval()

    rng = np.random.RandomState(args.seed)

    # 1. Calibrate D-score distribution
    calib_scores = []
    with torch.no_grad():
        for start in range(0, args.calib_n, args.batch):
            bs = min(args.batch, args.calib_n - start)
            z = torch.from_numpy(rng.randn(bs, G.z_dim)).to(device)
            imgs = G(z, None, truncation_psi=args.trunc, noise_mode="const")
            logits = D(imgs, None).squeeze(-1)
            calib_scores.extend(logits.cpu().tolist())

    calib_arr = np.array(calib_scores, dtype=np.float32)
    thresh = float(args.threshold) if args.threshold is not None else float(np.percentile(calib_arr, args.percentile))
    print(
        f"[Calibration n={len(calib_arr)}] min={calib_arr.min():.3f}, p50={np.median(calib_arr):.3f}, "
        f"p82={np.percentile(calib_arr, 82):.3f}, max={calib_arr.max():.3f} -> D_threshold={thresh:.3f}"
    )

    # 2. Sample & dual-filter until target_pass images pass
    passed = []
    total_tested = 0
    max_attempts = args.target_pass * 20
    with torch.no_grad():
        while len(passed) < args.target_pass and total_tested < max_attempts:
            z = torch.from_numpy(rng.randn(args.batch, G.z_dim)).to(device)
            imgs = G(z, None, truncation_psi=args.trunc, noise_mode="const")
            logits = D(imgs, None).squeeze(-1).cpu().tolist()
            imgs_u8 = (imgs.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()

            for idx in range(args.batch):
                total_tested += 1
                d_score = float(logits[idx])
                bw, fg_ratio, bun_ratio, bot_ratio, chroma, sharpness = structural_quality(imgs_u8[idx])
                if (
                    d_score >= thresh
                    and bw >= args.min_border
                    and 0.32 <= fg_ratio <= 0.70
                    and bun_ratio >= 0.20
                    and bot_ratio >= 0.10
                    and chroma >= 65.0
                    and sharpness >= 450.0
                ):
                    passed.append((d_score, bw, bun_ratio, bot_ratio, chroma, sharpness, imgs_u8[idx]))
                    if len(passed) >= args.target_pass:
                        break

    # Sort descending by combined sharpness + D-score
    passed.sort(key=lambda x: x[0] + 0.0005 * x[5] + 0.01 * x[4], reverse=True)
    print(f"[Curation] Passed {len(passed)} / {total_tested} candidates (pass rate {len(passed)/max(1,total_tested)*100:.1f}%).")

    montage_256 = Image.new("RGB", (256 * 5, 256 * 5))
    records = []
    for i, (d_score, bw, bun_r, bot_r, chroma, sharpness, arr) in enumerate(passed):
        im = Image.fromarray(arr, "RGB")
        im.save(dir_256 / f"y{i+1}.png")
        r, col = divmod(i, 5)
        montage_256.paste(im, (col * 256, r * 256))
        records.append({
            "rank": i + 1,
            "file": f"y{i+1}.png",
            "d_score": round(d_score, 4),
            "border_white": round(bw, 2),
            "top_bun_ratio": round(bun_r, 3),
            "bot_bun_ratio": round(bot_r, 3),
            "chroma": round(chroma, 1),
            "sharpness": round(sharpness, 1),
        })

    montage_256.save(dir_256 / "montage_5x5_256.png")
    (dir_256 / "scores.json").write_text(
        json.dumps(
            {"d_threshold": round(thresh, 4), "min_border": args.min_border, "tested": total_tested, "samples": records},
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Real-ESRGAN 4x Super-Resolution (256 -> 1024)
    esrgan_exe = Path(args.esrgan_exe)
    if not esrgan_exe.exists():
        raise FileNotFoundError(f"Real-ESRGAN executable not found at {esrgan_exe}")

    print("[Real-ESRGAN] Upscaling 25 images 256x256 -> 1024x1024 (realesrgan-x4plus)...")
    for i in range(1, len(passed) + 1):
        in_p = dir_256 / f"y{i}.png"
        out_p = dir_1024 / f"y{i}.png"
        subprocess.run(
            [str(esrgan_exe), "-i", str(in_p), "-o", str(out_p), "-n", "realesrgan-x4plus", "-s", "4", "-f", "png"],
            cwd=str(esrgan_exe.parent),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # 4. Combine 25 x 1024x1024 images into 5120x5120 5x5 montage + 2560x2560 preview
    montage_1024 = Image.new("RGB", (1024 * 5, 1024 * 5))
    for i in range(len(passed)):
        im = Image.open(dir_1024 / f"y{i+1}.png").convert("RGB")
        r, col = divmod(i, 5)
        montage_1024.paste(im, (col * 1024, r * 1024))
    montage_1024.save(dir_1024 / "montage_5x5_1024.png", optimize=True)
    montage_1024.resize((2560, 2560), Image.Resampling.LANCZOS).save(dir_1024 / "montage_5x5_1024_preview.jpg", quality=94)
    print(f"[Done] Saved 25x 1024x1024 images + 5120x5120 montage in {dir_1024}")


if __name__ == "__main__":
    main()
