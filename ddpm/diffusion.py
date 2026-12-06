"""Gaussian diffusion: forward process, training loss, DDPM and DDIM samplers."""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_betas(T, schedule="linear", beta_start=1e-4, beta_end=0.02):
    if schedule == "linear":                       # Ho et al. 2020
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    if schedule == "cosine":                       # Nichol & Dhariwal 2021
        s = 0.008
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        abar = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
        abar = abar / abar[0]
        return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    raise ValueError(schedule)


def extract(a, t, x):
    """Pick a[t] for each batch element and reshape to broadcast against x."""
    return a.gather(0, t).float().view(-1, *([1] * (x.dim() - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, T=1000, schedule="linear", beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.T = T
        betas = make_betas(T, schedule, beta_start, beta_end)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        reg = lambda n, v: self.register_buffer(n, v.float())
        reg("betas", betas)
        reg("alphas", alphas)
        reg("abar", abar)
        reg("sqrt_abar", abar.sqrt())
        reg("sqrt_1m_abar", (1 - abar).sqrt())

    # ---- forward process q(x_t | x_0) ----
    def q_sample(self, x0, t, noise):
        return extract(self.sqrt_abar, t, x0) * x0 + extract(self.sqrt_1m_abar, t, x0) * noise

    # ---- simplified training objective L_simple ----
    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    # ---- ancestral DDPM sampler (T network evaluations) ----
    @torch.no_grad()
    def sample_ddpm(self, model, shape, device):
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            mean = (x - self.betas[i] / self.sqrt_1m_abar[i] * eps) / self.alphas[i].sqrt()
            x = mean + self.betas[i].sqrt() * torch.randn_like(x) if i > 0 else mean
        return x.clamp(-1, 1)

    # ---- DDIM sampler (Song et al. 2021): same trained model, fewer steps ----
    @torch.no_grad()
    def sample_ddim(self, model, shape, device, steps=100, eta=0.0):
        x = torch.randn(shape, device=device)
        times = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for idx, i in enumerate(times):
            prev = times[idx + 1] if idx + 1 < len(times) else -1
            ab = self.abar[i]
            ab_prev = self.abar[prev] if prev >= 0 else torch.tensor(1.0, device=device)
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()          # keep eps consistent with clipped x0
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and prev >= 0:
                x = x + sigma * torch.randn_like(x)
        return x.clamp(-1, 1)

    def sample(self, model, shape, device, sampler="ddim", steps=100, eta=0.0):
        if sampler == "ddpm":
            return self.sample_ddpm(model, shape, device)
        return self.sample_ddim(model, shape, device, steps, eta)


class EMA:
    """Exponential moving average of model weights (used for sampling)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))        # warm-up early in training
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
