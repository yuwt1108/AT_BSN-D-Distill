"""Run the three released denoisers, or benchmark their CUDA forward passes."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from models.arch_atbsn import N_BSN
from models.student import FastUNet5

ROOT = Path(__file__).resolve().parent


class Teacher(N_BSN):
    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="reflect")
        return super().forward(x)[:, :, :h, :w]


def models():
    path = ROOT / "teacher_ckpt/atbsn-d_best_siddmedium_37p91_6w2.pth"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    teacher = Teacher()
    teacher.load_state_dict({k[5:]: v for k, v in weights.items() if k.startswith("nbsn.")})
    yield "atbsn_d", teacher, 255
    for ch in (32, 24):
        path = ROOT / f"ckpts/best_ch{ch}.pth"
        model = FastUNet5(mid_ch=ch)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
        yield f"ch{ch}", model, 1


@torch.inference_mode()
def benchmark():
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires CUDA")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
    torch.manual_seed(10)
    x = torch.rand(1, 3, 1024, 1224, device="cuda", dtype=torch.float16)
    for name, model, scale in models():
        model.eval().cuda().half()
        inp = x * scale
        for _ in range(20):
            model(inp)
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            out = model(inp)
        end.record()
        end.synchronize()
        assert out.shape == x.shape and torch.isfinite(out).all()
        ms = start.elapsed_time(end) / 100
        print(name, sum(p.numel() for p in model.parameters()), f"{ms:.3f} ms {1000/ms:.2f} FPS", flush=True)


@torch.inference_mode()
def denoise(source, dest):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with Image.open(source) as im:
        x = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().to(device)
    dest.mkdir(exist_ok=True, parents=True)
    for name, model, scale in models():
        pred = model.eval().to(device)(x / (255 / scale)) * (255 / scale)
        assert pred.shape == x.shape and torch.isfinite(pred).all()
        rgb = pred[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
        Image.fromarray(rgb).save(dest / f"{source.stem}_{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--input", type=Path, default=ROOT / "噪声图片/test_03_noisy_0750.png")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/demo")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        denoise(args.input, args.out)
