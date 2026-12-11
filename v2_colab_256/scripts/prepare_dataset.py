"""
Dataset preparation & expansion script for Burger StyleGAN2-ADA (256x256).
1. Copies existing cleaned Burger_v2 (963 images, 256x256 white-bg).
2. Downloads extra hamburger images from:
   - HuggingFace ethz/food101 (hamburger class, ~1,000 images)
   - Bing Image Search via icrawler (studio/isolated burgers)
3. Filters non-burger / collage / text images using CLIP (ViT-B-32).
4. Removes messy backgrounds using rembg (BiRefNet / ISNet) and centers
   each burger on a 256x256 pure white canvas (matching Burger_modify.m).
5. Deduplicates via perceptual hash (phash) and saves final 256x256 PNGs.
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import List, Optional

import imagehash
import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description="Prepare 2000+ 256x256 burger dataset")
    p.add_argument("--base_dir", type=str, required=True, help="Path to existing Burger_v2 (963 imgs)")
    p.add_argument("--out_dir", type=str, default="./dataset_256", help="Output 256x256 dataset dir")
    p.add_argument("--raw_dir", type=str, default="./raw_extra_burgers", help="Temp dir for crawled imgs")
    p.add_argument("--target_total", type=int, default=2200, help="Target total images")
    p.add_argument("--bing_per_query", type=int, default=350, help="Bing images per search query")
    p.add_argument("--skip_food101", action="store_true", help="Skip HuggingFace food101 download")
    p.add_argument("--skip_bing", action="store_true", help="Skip Bing image crawling")
    p.add_argument("--min_res", type=int, default=180, help="Minimum width/height for raw images")
    return p.parse_args()


def download_food101_burgers(raw_dir: Path) -> int:
    """Download hamburger class from HuggingFace ethz/food101."""
    out = raw_dir / "food101"
    out.mkdir(parents=True, exist_ok=True)
    existing = list(out.glob("*.jpg"))
    if len(existing) >= 900:
        print(f"[Food-101] Already have {len(existing)} images, skipping download.")
        return len(existing)

    print("[Food-101] Streaming ethz/food101 hamburger class...")
    from datasets import load_dataset

    count = 0
    for split in ["train", "validation"]:
        ds = load_dataset("ethz/food101", split=split, streaming=True)
        # In ethz/food101, label 53 is 'hamburger'
        for idx, item in enumerate(ds):
            if item["label"] == 53:
                img: Image.Image = item["image"].convert("RGB")
                img.save(out / f"food101_{split}_{count:04d}.jpg", quality=95)
                count += 1
    print(f"[Food-101] Downloaded {count} hamburger images.")
    return count


def crawl_bing_burgers(raw_dir: Path, per_query: int = 350) -> int:
    """Crawl clean burger images from Bing using icrawler."""
    from icrawler.builtin import BingImageCrawler

    queries = [
        "gourmet cheeseburger white background",
        "double cheeseburger isolated studio photo",
        "hamburger food photography",
        "crispy chicken burger white background",
        "bacon burger studio shot",
    ]
    total = 0
    for i, q in enumerate(queries):
        q_dir = raw_dir / f"bing_{i}"
        q_dir.mkdir(parents=True, exist_ok=True)
        if len(list(q_dir.glob("*"))) >= per_query * 0.6:
            total += len(list(q_dir.glob("*")))
            continue
        print(f"[Bing] Crawling ({i+1}/{len(queries)}): {q}")
        crawler = BingImageCrawler(
            downloader_threads=8,
            storage={"root_dir": str(q_dir)},
        )
        crawler.crawl(keyword=q, max_num=per_query, min_size=(200, 200))
        total += len(list(q_dir.glob("*")))
    print(f"[Bing] Total raw crawled files: {total}")
    return total


def clip_filter_images(image_paths: List[Path], batch_size: int = 64) -> List[Path]:
    """Filter images using CLIP to keep clean single-burger photos."""
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    pos_prompts = [
        "a clean food photo of a single hamburger or cheeseburger",
        "a studio photograph of a delicious burger",
    ]
    neg_prompts = [
        "a collage of multiple food photos",
        "menu text, logo, or advertisement poster",
        "french fries or drink without a burger",
        "cartoon drawing, illustration, or 3d icon",
        "a person's face or hands covering the food",
    ]
    all_prompts = pos_prompts + neg_prompts
    with torch.no_grad():
        text_tokens = tokenizer(all_prompts).to(device)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    kept: List[Path] = []
    for i in tqdm(range(0, len(image_paths), batch_size), desc="CLIP Filtering"):
        batch_paths = image_paths[i : i + batch_size]
        imgs, valid_paths = [], []
        for p in batch_paths:
            try:
                im = Image.open(p).convert("RGB")
                imgs.append(preprocess(im))
                valid_paths.append(p)
            except Exception:
                continue
        if not imgs:
            continue
        image_input = torch.stack(imgs).to(device)
        with torch.no_grad():
            img_features = model.encode_image(image_input)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            logits = (100.0 * img_features @ text_features.T).softmax(dim=-1)
            pos_score = logits[:, : len(pos_prompts)].sum(dim=-1)
        for p, score in zip(valid_paths, pos_score.tolist()):
            if score >= 0.65:
                kept.append(p)
    print(f"[CLIP] Kept {len(kept)} / {len(image_paths)} images (score >= 0.65).")
    return kept


def center_on_white_256(img_rgba: Image.Image, target_size: int = 256, pad_ratio: float = 0.08) -> Optional[Image.Image]:
    """Crop tight alpha bounding box and center on 256x256 white canvas."""
    arr = np.array(img_rgba)
    if arr.shape[2] < 4:
        return None
    alpha = arr[:, :, 3]
    mask = alpha > 24
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    if bw < 64 or bh < 64:
        return None
    fg_ratio = mask[y0:y1, x0:x1].mean()
    if fg_ratio < 0.25:
        return None

    cropped = img_rgba.crop((x0, y0, x1, y1))
    max_side = int(target_size * (1.0 - 2 * pad_ratio))
    scale = min(max_side / bw, max_side / bh)
    nw, nh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy), mask=resized.split()[3])
    return canvas


def main():
    args = parse_args()
    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy & hash existing Burger_v2 (priority)
    hashes = []
    saved_count = 0
    base_files = sorted([p for p in base_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    print(f"[Base] Loading {len(base_files)} images from {base_dir}...")
    for p in tqdm(base_files, desc="Copying Burger_v2"):
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            if im.size != (256, 256):
                im = im.resize((256, 256), Image.Resampling.LANCZOS)
            h = imagehash.phash(im)
            if any(h - eh <= 4 for eh in hashes):
                continue
            hashes.append(h)
            im.save(out_dir / f"burger_{saved_count:05d}.png")
            saved_count += 1
        except Exception:
            continue
    print(f"[Base] Saved {saved_count} unique base images.")

    # 2. Download extra images
    if not args.skip_food101:
        download_food101_burgers(raw_dir)
    if not args.skip_bing:
        crawl_bing_burgers(raw_dir, per_query=args.bing_per_query)

    # 3. Collect raw candidates
    cand_paths = []
    for p in raw_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            try:
                with Image.open(p) as im:
                    w, h = im.size
                if min(w, h) >= args.min_res and max(w, h) / min(w, h) <= 2.2:
                    cand_paths.append(p)
            except Exception:
                continue
    print(f"[Candidates] Found {len(cand_paths)} valid raw candidates.")

    # 4. CLIP filter
    filtered_paths = clip_filter_images(cand_paths)

    # 5. Background removal + 256x256 white-bg centering + dedup
    from rembg import new_session, remove

    session = new_session("isnet-general-use")
    for p in tqdm(filtered_paths, desc="rembg + 256x256"):
        if saved_count >= args.target_total:
            break
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            rgba = remove(im, session=session)
            out_im = center_on_white_256(rgba, target_size=256, pad_ratio=0.08)
            if out_im is None:
                continue
            h = imagehash.phash(out_im)
            if any(h - eh <= 6 for eh in hashes):
                continue
            hashes.append(h)
            out_im.save(out_dir / f"burger_{saved_count:05d}.png")
            saved_count += 1
        except Exception:
            continue

    print(f"[Done] Final dataset size: {saved_count} images in {out_dir}")


if __name__ == "__main__":
    main()
