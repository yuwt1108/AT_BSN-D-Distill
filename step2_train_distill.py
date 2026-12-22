"""Step 2: Secondary distillation of FastUNet5 (mid_ch=24 or 32) from ATBSN_D pseudo-GT.

Saves ckpts/best_ch{mid_ch}.pth and ckpts/latest_ch{mid_ch}.pth, evaluating every epoch
on SIDD Validation (1280 images with real clean GT).
"""
import argparse
import glob
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.student import FastUNet5

NSP_REPO = Path(os.environ.get("NSP_REPO", "."))


def set_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_ssim_batch(img1, img2):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    coords = torch.arange(11, device=img1.device, dtype=img1.dtype) - 5.0
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum()).unsqueeze(1)
    win = (g @ g.t()).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1)

    mu1 = F.conv2d(img1, win, padding=5, groups=3)
    mu2 = F.conv2d(img2, win, padding=5, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, win, padding=5, groups=3) - mu1_sq
    s2 = F.conv2d(img2 * img2, win, padding=5, groups=3) - mu2_sq
    s12 = F.conv2d(img1 * img2, win, padding=5, groups=3) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return ssim_map.mean(dim=(1, 2, 3))


class CachedDistillDataset(Dataset):
    def __init__(self, pairs, patches_per_img=32, cache_size=288, crop_size=256, seed=10):
        self.crop_size = crop_size
        self.noisy_patches = []
        self.target_patches = []

        def load_one(item):
            idx, (nf, tf) = item
            lrng = np.random.RandomState(seed + idx)
            n_im = np.array(Image.open(nf).convert("RGB"), dtype=np.uint8)
            t_im = np.array(Image.open(tf).convert("RGB"), dtype=np.uint8)
            assert n_im.shape == t_im.shape, f"Shape mismatch: {nf}"
            H, W, _ = n_im.shape
            np_list, tp_list = [], []
            for _ in range(patches_per_img):
                y = lrng.randint(0, H - cache_size + 1)
                x = lrng.randint(0, W - cache_size + 1)
                np_list.append(n_im[y:y + cache_size, x:x + cache_size].copy())
                tp_list.append(t_im[y:y + cache_size, x:x + cache_size].copy())
            return np_list, tp_list

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            for np_list, tp_list in ex.map(load_one, enumerate(pairs)):
                self.noisy_patches.extend(np_list)
                self.target_patches.extend(tp_list)
        mem_gb = len(self.noisy_patches) * cache_size * cache_size * 3 * 2 / (1024 ** 3)
        print(f"Cached {len(self.noisy_patches)} patch pairs ({cache_size}x{cache_size}, {mem_gb:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

    def __len__(self):
        return len(self.noisy_patches)

    def __getitem__(self, idx):
        n = self.noisy_patches[idx]
        t = self.target_patches[idx]
        H, W, _ = n.shape
        cs = self.crop_size
        if H > cs or W > cs:
            y = random.randint(0, H - cs)
            x = random.randint(0, W - cs)
            n = n[y:y + cs, x:x + cs]
            t = t[y:y + cs, x:x + cs]
        if random.random() < 0.5:
            n, t = n[:, ::-1], t[:, ::-1]
        if random.random() < 0.5:
            n, t = n[::-1, :], t[::-1, :]
        k = random.randint(0, 3)
        if k:
            n, t = np.rot90(n, k), np.rot90(t, k)
        n = torch.from_numpy(np.ascontiguousarray(n)).permute(2, 0, 1).float().div_(255.0)
        t = torch.from_numpy(np.ascontiguousarray(t)).permute(2, 0, 1).float().div_(255.0)
        return n, t


class ValDataset(Dataset):
    def __init__(self, noisy_dir, gt_dir):
        n_files = sorted(glob.glob(os.path.join(noisy_dir, "*.png")))
        g_files = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
        assert len(n_files) == len(g_files) and len(n_files) > 0
        self.data = [
            (
                np.array(Image.open(nf).convert("RGB"), dtype=np.uint8),
                np.array(Image.open(gf).convert("RGB"), dtype=np.uint8),
            )
            for nf, gf in zip(n_files, g_files)
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        n, g = self.data[idx]
        return (
            torch.from_numpy(n).permute(2, 0, 1).float().div_(255.0),
            torch.from_numpy(g).permute(2, 0, 1).float().div_(255.0),
        )


@torch.inference_mode()
def evaluate(model, val_loader, device):
    model.eval()
    psnr_sum, ssim_sum, total = 0.0, 0.0, 0
    for n, g in val_loader:
        n, g = n.to(device, non_blocking=True), g.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(n)
        pred_q = torch.round(pred.float().clamp_(0.0, 1.0) * 255.0) / 255.0
        mse = ((pred_q - g) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr_sum += (-10.0 * torch.log10(mse)).sum().item()
        ssim_sum += compute_ssim_batch(pred_q, g).sum().item()
        total += n.size(0)
    return psnr_sum / total, ssim_sum / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidd_root", default=str(NSP_REPO / "datasets/SIDD/SIDD_Medium_Srgb/Data"))
    ap.add_argument("--pseudo_root", default="pseudo_gt/SIDD_Medium")
    ap.add_argument("--val_noisy", default=str(NSP_REPO / "datasets/SIDD/valid_data/sidd_v_noisy"))
    ap.add_argument("--val_gt", default=str(NSP_REPO / "datasets/SIDD/valid_data/sidd_v_clean"))
    ap.add_argument("--out_dir", default="ckpts")
    ap.add_argument("--mid_ch", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patches_per_img", type=int, default=32)
    ap.add_argument("--seed", type=int, default=10)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    noisy_files = sorted(glob.glob(os.path.join(args.sidd_root, "*", "*_NOISY_*.PNG")))
    pairs = []
    for nf in noisy_files:
        rel = Path(nf).relative_to(args.sidd_root)
        tf = Path(args.pseudo_root) / rel
        assert tf.exists(), f"Missing pseudo GT: {tf}"
        pairs.append((nf, str(tf)))
    print(f"[ch={args.mid_ch}] Matched {len(pairs)} (noisy, ATBSN_D pseudo_gt) pairs", flush=True)

    train_ds = CachedDistillDataset(pairs, patches_per_img=args.patches_per_img,
                                    cache_size=288, crop_size=256, seed=args.seed)
    val_ds = ValDataset(args.val_noisy, args.val_gt)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    model = FastUNet5(in_ch=3, out_ch=3, mid_ch=args.mid_ch).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"Student FastUNet5(mid_ch={args.mid_ch}, params={nparams:,}) on {torch.cuda.get_device_name(0)}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()
    criterion = nn.L1Loss()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    best_path = out_dir / f"best_ch{args.mid_ch}.pth"
    latest_path = out_dir / f"latest_ch{args.mid_ch}.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, steps = 0.0, 0
        for n, t in train_loader:
            n, t = n.to(device, non_blocking=True), t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(n)
                loss = criterion(pred, t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
            steps += 1
        scheduler.step()

        val_psnr, val_ssim = evaluate(model, val_loader, device)
        dt = time.time() - t0
        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save({
                "epoch": epoch,
                "psnr": val_psnr,
                "ssim": val_ssim,
                "model_config": {"arch": "FastUNet5", "mid_ch": args.mid_ch},
                "model_state_dict": model.state_dict(),
            }, best_path)

        if epoch % 10 == 0 or epoch == 1 or is_best or epoch == args.epochs:
            star = " *BEST*" if is_best else ""
            print(
                f"[ch={args.mid_ch}] Epoch {epoch:03d}/{args.epochs} | lr={optimizer.param_groups[0]['lr']:.2e} "
                f"| loss={loss_sum/steps:.5f} | SIDD Val PSNR={val_psnr:.2f} dB SSIM={val_ssim:.4f} "
                f"| best={best_psnr:.2f} | {dt:.1f}s{star}",
                flush=True,
            )

    torch.save({
        "epoch": args.epochs,
        "psnr": val_psnr,
        "ssim": val_ssim,
        "model_config": {"arch": "FastUNet5", "mid_ch": args.mid_ch},
        "model_state_dict": model.state_dict(),
    }, latest_path)
    print(f"[ch={args.mid_ch}] Training finished. Best SIDD Val PSNR = {best_psnr:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
