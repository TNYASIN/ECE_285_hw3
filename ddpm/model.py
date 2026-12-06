"""U-Net noise predictor eps_theta(x_t, t), following Ho et al. (2020)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal embedding of integer timesteps t (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]   # inject timestep
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Single-head self-attention over spatial positions."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).unbind(1)   # each (B, C, N)
        attn = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(C), dim=-1)   # (B, N, N)
        h = (v @ attn.transpose(1, 2)).reshape(B, C, H, W)
        return x + self.proj(h)


class ResAttn(nn.Module):
    def __init__(self, cin, cout, tdim, dropout, attn):
        super().__init__()
        self.res = ResBlock(cin, cout, tdim, dropout)
        self.attn = AttnBlock(cout) if attn else nn.Identity()

    def forward(self, x, temb):
        return self.attn(self.res(x, temb))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x, temb):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, temb):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, ch=64, ch_mult=(1, 2, 3, 4), num_res=2,
                 attn_res=(16,), dropout=0.1, img_size=64):
        super().__init__()
        self.ch = ch
        tdim = ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(in_ch, ch, 3, padding=1)

        # Encoder: every layer produces one skip connection.
        self.down = nn.ModuleList()
        chans, cur, res = [ch], ch, img_size
        for i, m in enumerate(ch_mult):
            for _ in range(num_res):
                self.down.append(ResAttn(cur, ch * m, tdim, dropout, res in attn_res))
                cur = ch * m
                chans.append(cur)
            if i != len(ch_mult) - 1:
                self.down.append(Down(cur))
                res //= 2
                chans.append(cur)

        self.mid1 = ResAttn(cur, cur, tdim, dropout, attn=True)
        self.mid2 = ResBlock(cur, cur, tdim, dropout)

        # Decoder: consumes skips in reverse order.
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                self.up.append(ResAttn(cur + chans.pop(), ch * m, tdim, dropout, res in attn_res))
                cur = ch * m
            if i != 0:
                self.up.append(Up(cur))
                res *= 2
        assert not chans

        self.out = nn.Sequential(nn.GroupNorm(32, cur), nn.SiLU(), nn.Conv2d(cur, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.inc(x)
        hs = [h]
        for layer in self.down:
            h = layer(h, temb)
            hs.append(h)
        h = self.mid2(self.mid1(h, temb), temb)
        for layer in self.up:
            if isinstance(layer, ResAttn):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb)
        return self.out(h)
