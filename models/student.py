"""5-level lightweight non-blind-spot U-Net student (N_BSN topology with configurable mid_channels).

Preserves the exact 5-level receptive field of ATBSN_D (N_BSN) so heavy noise does not
leave low-frequency color blotches, while scaling mid_channels (e.g. 24 or 32) for
real-time 1224x1024 inference on RTX 3060. Operates in [0, 1] RGB with auto pad-to-32
and global residual skip.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3x3(nn.Module):
    def __init__(self, in_ch, out_ch, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.conv(x))


class EncStage(nn.Module):
    def __init__(self, in_ch, out_ch, reduce=True):
        super().__init__()
        self.conv = Conv3x3(in_ch, out_ch, act=True)
        self.pool = nn.MaxPool2d(2) if reduce else nn.Identity()

    def forward(self, x):
        return self.pool(self.conv(x))


class DecStage(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, increase=True, final=False):
        super().__init__()
        self.conv1 = Conv3x3(in_ch, mid_ch, act=True)
        self.conv2 = Conv3x3(mid_ch, out_ch, act=not final)
        self.up = nn.Upsample(scale_factor=2, mode="nearest") if increase else nn.Identity()

    def forward(self, x, skip):
        x = torch.cat((x, skip), dim=1)
        x = self.conv2(self.conv1(x))
        return self.up(x)


class FastUNet5(nn.Module):
    """5-level U-Net matching ATBSN_D's N_BSN topology with configurable mid_channels."""
    def __init__(self, in_ch=3, out_ch=3, mid_ch=24):
        super().__init__()
        self.intro = Conv3x3(in_ch, mid_ch, act=True)
        self.enc1 = EncStage(mid_ch, mid_ch, reduce=True)
        self.enc2 = EncStage(mid_ch, mid_ch, reduce=True)
        self.enc3 = EncStage(mid_ch, mid_ch, reduce=True)
        self.enc4 = EncStage(mid_ch, mid_ch, reduce=True)
        self.enc5 = EncStage(mid_ch, mid_ch, reduce=True)
        self.enc6 = EncStage(mid_ch, mid_ch, reduce=False)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec5 = DecStage(mid_ch * 2, mid_ch * 2, mid_ch * 2, increase=True)
        self.dec4 = DecStage(mid_ch * 3, mid_ch * 2, mid_ch * 2, increase=True)
        self.dec3 = DecStage(mid_ch * 3, mid_ch * 2, mid_ch * 2, increase=True)
        self.dec2 = DecStage(mid_ch * 3, mid_ch * 2, mid_ch * 2, increase=True)
        self.dec1 = DecStage(mid_ch * 2 + in_ch, mid_ch * 2, out_ch, increase=False, final=True)

    def forward(self, x):
        _, _, h, w = x.shape
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        inp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

        f = self.intro(inp)
        x1 = self.enc1(f)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        x5 = self.enc5(x4)
        h_feat = self.up(self.enc6(x5))
        h_feat = self.dec5(h_feat, x4)
        h_feat = self.dec4(h_feat, x3)
        h_feat = self.dec3(h_feat, x2)
        h_feat = self.dec2(h_feat, x1)
        out = inp + self.dec1(h_feat, inp)
        return out[:, :, :h, :w] if (ph or pw) else out


if __name__ == "__main__":
    for ch in (24, 32):
        m = FastUNet5(mid_ch=ch)
        y = m(torch.rand(1, 3, 1024, 1224))
        assert y.shape == (1, 3, 1024, 1224)
        print(f"FastUNet5(mid_ch={ch}) OK: params={sum(p.numel() for p in m.parameters()):,}")
