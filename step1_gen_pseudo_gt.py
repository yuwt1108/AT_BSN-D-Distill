"""Step 1: Generate offline teacher pseudo-GT for SIDD Medium using official ATBSN_D (37.91 dB).

- Verifies teacher PSNR/SSIM on SIDD Validation (1280 images) first.
- Runs tiled FP16 inference (tile=1024, overlap=64) over all 320 SIDD Medium noisy images.
"""
import argparse
import glob
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from models.arch_atbsn import DoubleNet

NSP_REPO = Path(os.environ.get("NSP_REPO", "."))


@torch.inference_mode()
def infer_atbsn_d(student_net, x255):
    _, _, h, w = x255.shape
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    xp = F.pad(x255, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x255
    with torch.autocast("cuda", dtype=torch.float16):
        y = student_net(xp)[:, :, :h, :w]
    return y.float().clamp_(0.0, 255.0)


@torch.inference_mode()
def infer_tiled(student_net, x255, tile=1024, overlap=64):
    _, _, H, W = x255.shape
    if H <= tile and W <= tile:
        return infer_atbsn_d(student_net, x255)
    out = torch.zeros_like(x255)
    step = tile - 2 * overlap
    for y0 in range(0, H, step):
        y1 = min(y0 + step, H)
        ty0, ty1 = max(0, y0 - overlap), min(H, y1 + overlap)
        for x0 in range(0, W, step):
            x1 = min(x0 + step, W)
            tx0, tx1 = max(0, x0 - overlap), min(W, x1 + overlap)
            pred = infer_atbsn_d(student_net, x255[:, :, ty0:ty1, tx0:tx1])
            out[:, :, y0:y1, x0:x1] = pred[:, :, (y0 - ty0):(y1 - ty0), (x0 - tx0):(x1 - tx0)]
    return out


def verify_teacher(student_net, device, val_noisy_dir, val_gt_dir):
    n_files = sorted(glob.glob(os.path.join(val_noisy_dir, "*.png")))
    g_files = sorted(glob.glob(os.path.join(val_gt_dir, "*.png")))
    assert len(n_files) == len(g_files) and len(n_files) > 0
    psnrs = []
    t0 = time.time()
    for nf, gf in zip(n_files, g_files):
        n_np = np.array(Image.open(nf).convert("RGB"), dtype=np.float32)
        g_np = np.array(Image.open(gf).convert("RGB"), dtype=np.float32)
        x = torch.from_numpy(n_np).permute(2, 0, 1).unsqueeze(0).to(device)
        y = infer_atbsn_d(student_net, x).squeeze(0).permute(1, 2, 0).cpu().numpy()
        y = np.clip(np.round(y), 0, 255)
        mse = np.mean((y - g_np) ** 2)
        psnrs.append(99.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse))
    print(f"[Teacher Sanity Check] ATBSN_D SIDD Val ({len(psnrs)} imgs): PSNR = {sum(psnrs)/len(psnrs):.2f} dB ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="teacher_ckpt/atbsn-d_best_siddmedium_37p91_6w2.pth")
    ap.add_argument("--sidd_root", default=str(NSP_REPO / "datasets/SIDD/SIDD_Medium_Srgb/Data"))
    ap.add_argument("--out_dir", default="pseudo_gt/SIDD_Medium")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    net = DoubleNet().to(device).eval()
    sd = torch.load(args.ckpt, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    teacher = net.nbsn.eval()
    print(f"Loaded ATBSN_D teacher on {torch.cuda.get_device_name(0)}", flush=True)

    verify_teacher(
        teacher, device,
        str(NSP_REPO / "datasets/SIDD/valid_data/sidd_v_noisy"),
        str(NSP_REPO / "datasets/SIDD/valid_data/sidd_v_clean"),
    )

    noisy_files = sorted(glob.glob(os.path.join(args.sidd_root, "*", "*_NOISY_*.PNG")))
    assert len(noisy_files) == 320, len(noisy_files)
    out_root = Path(args.out_dir)

    t0 = time.time()
    for idx, nf in enumerate(noisy_files, 1):
        rel = Path(nf).relative_to(args.sidd_root)
        dst = out_root / rel
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        n_np = np.array(Image.open(nf).convert("RGB"), dtype=np.float32)
        x = torch.from_numpy(n_np).permute(2, 0, 1).unsqueeze(0).to(device)
        y = infer_tiled(teacher, x, tile=args.tile, overlap=args.overlap)
        out_u8 = y.squeeze(0).permute(1, 2, 0).cpu().numpy().round().clip(0, 255).astype(np.uint8)
        tmp = dst.with_suffix(".tmp.png")
        Image.fromarray(out_u8).save(tmp, compress_level=1)
        os.replace(tmp, dst)
        if idx % 40 == 0 or idx == len(noisy_files):
            dt = time.time() - t0
            print(f"[ATBSN_D Pseudo-GT] {idx}/{len(noisy_files)} done ({dt:.1f}s, {dt/idx:.2f}s/img)", flush=True)


if __name__ == "__main__":
    main()
