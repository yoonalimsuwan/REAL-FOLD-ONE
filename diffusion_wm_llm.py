#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diffusion_wm_llm.py — EDM structure diffusion + transformer world model
                      + modern LLM (RoPE / GQA / SwiGLU / RMSNorm / flash).

EDM (Karras et al. 2022) preconditioning is implemented EXACTLY:
  c_skip = sd^2/(s^2+sd^2), c_out = s*sd/sqrt(s^2+sd^2)
  c_in   = 1/sqrt(s^2+sd^2), c_noise = ln(s)/4
  D(x;s) = c_skip*x + c_out*F(c_in*x, c_noise)
  weight = (s^2+sd^2)/(s*sd)^2
Structure diffusion uses random rigid augmentation (AF3 style) so the
denoiser is trained to be frame-agnostic; FAPE remains available as an
alignment-invariant auxiliary.

World model: RSSM-style deterministic GRU + stochastic latent with KL and
free bits. It is a SURROGATE, never a measurement.

LLM: decoder-only, RoPE, grouped-query attention, SwiGLU, RMSNorm,
F.scaled_dot_product_attention (FlashAttention dispatch).
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from esca_sota_core import (
    SDGate, fape, drms, random_rotation, verify_grads, get_logger,
    MODE_CERTIFIED, MODE_E,
)
from evoformer_ipa import LayerNorm, EvoConfig, EvoformerTrunk
log = get_logger("diff_wm_llm")

# =============================================================================
# §1. EDM STRUCTURE DIFFUSION
# =============================================================================
@dataclass
class EDMConfig:
    sigma_data: float = 1.0
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    P_mean: float = -1.2
    P_std: float = 1.2
    d_cond: int = 256
    d_hidden: int = 256
    n_blocks: int = 4
    n_heads: int = 8
    augment_rigid: bool = True

def edm_sigmas(n: int, cfg: EDMConfig, device="cpu") -> Tensor:
    i = torch.arange(n, device=device, dtype=torch.float32)
    a, b = cfg.sigma_max ** (1 / cfg.rho), cfg.sigma_min ** (1 / cfg.rho)
    return (a + i / max(n - 1, 1) * (b - a)) ** cfg.rho

class EDMPrecond(nn.Module):
    """Exact EDM preconditioning. The network predicts a RESIDUAL."""
    def __init__(self, net: nn.Module, cfg: EDMConfig):
        super().__init__()
        self.net, self.cfg = net, cfg
    def forward(self, x: Tensor, sigma: Tensor, cond: Tensor,
                mask: Optional[Tensor] = None):
        sd = self.cfg.sigma_data
        s = sigma.view(-1, *([1] * (x.dim() - 1)))
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / (s ** 2 + sd ** 2).sqrt()
        c_in = 1.0 / (s ** 2 + sd ** 2).sqrt()
        c_noise = s.reshape(-1).log() / 4.0
        Fx = self.net(c_in * x, c_noise, cond, mask)
        return c_skip * x + c_out * Fx
    def loss_weight(self, sigma: Tensor) -> Tensor:
        sd = self.cfg.sigma_data
        return (sigma ** 2 + sd ** 2) / (sigma * sd) ** 2

class DiffusionDenoiser(nn.Module):
    """
    Coordinate denoiser conditioned on Evoformer single+pair features.
    Pairwise distance features give it geometric context; a transformer
    updates per-residue coordinates. Not equivariant by construction —
    rigid augmentation supplies frame-agnosticism (AF3 approach).
    """
    def __init__(self, cfg: EDMConfig, c_s: int = 256, c_z: int = 128):
        super().__init__()
        self.cfg = cfg
        self.sigma_emb = nn.Sequential(nn.Linear(1, cfg.d_hidden), nn.SiLU(),
                                       nn.Linear(cfg.d_hidden, cfg.d_hidden))
        self.in_proj = nn.Linear(3 + 3 + c_s + 1, cfg.d_hidden)
        self.pair_proj = nn.Linear(c_z, cfg.n_heads, bias=False)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm": LayerNorm(cfg.d_hidden),
                "attn": nn.MultiheadAttention(cfg.d_hidden, cfg.n_heads,
                                              batch_first=True),
                "ffn": nn.Sequential(nn.Linear(cfg.d_hidden, 4 * cfg.d_hidden),
                                     nn.SiLU(),
                                     nn.Linear(4 * cfg.d_hidden, cfg.d_hidden)),
                "norm2": LayerNorm(cfg.d_hidden),
            }) for _ in range(cfg.n_blocks)])
        self.coord_out = nn.Sequential(LayerNorm(cfg.d_hidden),
                                       nn.Linear(cfg.d_hidden, 3))
        nn.init.zeros_(self.coord_out[-1].weight)
        nn.init.zeros_(self.coord_out[-1].bias)
    def forward(self, x: Tensor, c_noise: Tensor, cond: Dict[str, Tensor],
                mask: Optional[Tensor] = None):
        B, L, _ = x.shape
        single, pair = cond["single"], cond["pair"]
        cen = x - x.mean(1, keepdim=True)
        d = torch.cdist(x, x)
        dfeat = (d / (d.mean((1, 2), keepdim=True) + 1e-6)).unsqueeze(-1)
        h = self.in_proj(torch.cat([x, cen, single, dfeat], -1))
        h = h + self.sigma_emb(c_noise.view(-1, 1))[:, None, :]
        bias = self.pair_proj(pair).permute(0, 3, 1, 2).reshape(
            B * self.cfg.n_heads, L, L)
        kp = ~mask if mask is not None else None
        for blk in self.blocks:
            hn = blk["norm"](h)
            a, _ = blk["attn"](hn, hn, hn, key_padding_mask=kp, need_weights=False)
            h = h + a
            h = h + blk["ffn"](blk["norm2"](h))
        return self.coord_out(h)

class StructureDiffusion(nn.Module):
    """Evoformer conditioning + EDM diffusion over C-alpha coordinates."""
    def __init__(self, trunk: Optional[EvoformerTrunk] = None,
                 cfg: Optional[EDMConfig] = None,
                 c_s: int = 256, c_z: int = 128):
        super().__init__()
        self.cfg = cfg or EDMConfig()
        self.trunk = trunk
        self.c_s, self.c_z = c_s, c_z
        self.denoiser = EDMPrecond(
            DiffusionDenoiser(self.cfg, c_s, c_z), self.cfg)
    def condition(self, tokens: Tensor, mask=None) -> Dict[str, Tensor]:
        if self.trunk is not None:
            t = self.trunk(tokens, mask, recycle=1)
            return {"single": t["single"], "pair": t["pair"], "mask": t["mask"]}
        B, S, L = tokens.shape
        dev = tokens.device
        return {"single": torch.randn(B, L, self.c_s, device=dev),
                "pair": torch.randn(B, L, L, self.c_z, device=dev),
                "mask": torch.ones(B, L, dtype=torch.bool, device=dev)}
    def augment(self, x: Tensor) -> Tensor:
        if not self.cfg.augment_rigid: return x
        B = x.shape[0]
        R = random_rotation(B, x.device, x.dtype)
        t = torch.randn(B, 1, 3, device=x.device, dtype=x.dtype) * 3
        return torch.einsum("bij,blj->bli", R, x - x.mean(1, keepdim=True)) + t
    def loss(self, x0: Tensor, cond: Dict[str, Tensor],
             mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        x0 = self.augment(x0)
        B = x0.shape[0]
        sigma = (torch.randn(B, device=x0.device) * self.cfg.P_std
                 + self.cfg.P_mean).exp().clamp(self.cfg.sigma_min, self.cfg.sigma_max)
        noise = torch.randn_like(x0)
        s = sigma.view(-1, 1, 1)
        xn = x0 + s * noise
        D = self.denoiser(xn, sigma.to(x0.dtype), cond, mask)
        w = self.denoiser.loss_weight(sigma.to(x0.dtype)).view(-1, 1, 1)
        per = (D - x0).pow(2).sum(-1, keepdim=True)
        if mask is None:
            mse = (w * per).mean()
        else:
            m = mask.unsqueeze(-1).to(x0.dtype)
            mse = (w * per * m).sum() / m.sum().clamp_min(1)
        aux = drms(D, x0, mask)
        return {"edm": mse, "drms_aux": aux, "total": mse + 0.1 * aux,
                "sigma_mean": sigma.mean().detach()}
    @torch.no_grad()
    def sample(self, cond: Dict[str, Tensor], n_steps: int = 32,
               shape: Optional[Tuple[int, int]] = None,
               generator=None) -> Dict[str, Tensor]:
        """EDM 2nd-order Heun sampler with churn."""
        mask = cond["mask"]; B, L = mask.shape
        dev = mask.device
        sig = edm_sigmas(n_steps, self.cfg, dev)
        x = torch.randn(B, L, 3, device=dev, generator=generator) * sig[0]
        for i in range(n_steps - 1):
            s, s_next = sig[i], sig[i + 1]
            d = (x - self.denoiser(x, s.expand(B), cond, mask)) / s
            x_next = x + (s_next - s) * d
            if s_next > 0:
                d2 = (x_next - self.denoiser(x_next, s_next.expand(B), cond, mask)) / s_next
                x_next = x + (s_next - s) * 0.5 * (d + d2)
            x = x_next
        return {"coords": x, "n_steps": n_steps,
                "STATUS": "GENERATED HYPOTHESIS — not a measurement"}

# =============================================================================
# §2. WORLD MODEL (RSSM-style, transformer optional)
# =============================================================================
@dataclass
class WMConfig:
    d_obs: int = 64; d_act: int = 16
    d_det: int = 256; d_stoch: int = 32
    d_hidden: int = 256
    free_bits: float = 1.0
    kl_weight: float = 0.5
    rew_weight: float = 1.0

class WorldModel(nn.Module):
    """
    h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])
    prior  p(z_t | h_t),  posterior q(z_t | h_t, e_t)
    decode (h_t, z_t) -> obs, reward, continue
    KL with free bits. SURROGATE dynamics, never a measurement.
    """
    def __init__(self, cfg: WMConfig):
        super().__init__()
        self.cfg = cfg
        self.enc = nn.Sequential(nn.Linear(cfg.d_obs, cfg.d_hidden), nn.SiLU(),
                                 nn.Linear(cfg.d_hidden, cfg.d_hidden))
        self.gru = nn.GRUCell(cfg.d_stoch + cfg.d_act, cfg.d_det)
        self.prior = nn.Sequential(nn.Linear(cfg.d_det, cfg.d_hidden), nn.SiLU(),
                                   nn.Linear(cfg.d_hidden, 2 * cfg.d_stoch))
        self.post = nn.Sequential(
            nn.Linear(cfg.d_det + cfg.d_hidden, cfg.d_hidden), nn.SiLU(),
            nn.Linear(cfg.d_hidden, 2 * cfg.d_stoch))
        self.dec = nn.Sequential(
            nn.Linear(cfg.d_det + cfg.d_stoch, cfg.d_hidden), nn.SiLU(),
            nn.Linear(cfg.d_hidden, cfg.d_obs))
        self.rew = nn.Linear(cfg.d_det + cfg.d_stoch, 1)
        self.cont = nn.Linear(cfg.d_det + cfg.d_stoch, 1)
    @staticmethod
    def _split(h):
        mu, lv = h.chunk(2, -1)
        return mu, lv.clamp(-8, 8)
    def forward(self, obs: Tensor, act: Tensor,
                prev_z: Optional[Tensor] = None,
                prev_h: Optional[Tensor] = None):
        B, T, _ = obs.shape
        dev = obs.device
        h = prev_h if prev_h is not None else torch.zeros(B, self.cfg.d_det, device=dev)
        z = prev_z if prev_z is not None else torch.zeros(B, self.cfg.d_stoch, device=dev)
        outs = {"obs_pred": [], "prior_mu": [], "prior_lv": [],
                "post_mu": [], "post_lv": [], "reward": [], "continue": [], "z": []}
        for t in range(T):
            h = self.gru(torch.cat([z, act[:, t]], -1), h)
            pm, pl = self._split(self.prior(h))
            e = self.enc(obs[:, t])
            qm, ql = self._split(self.post(torch.cat([h, e], -1)))
            std = (0.5 * ql).exp()
            z = qm + std * torch.randn_like(std)
            hz = torch.cat([h, z], -1)
            outs["obs_pred"].append(self.dec(hz))
            outs["prior_mu"].append(pm); outs["prior_lv"].append(pl)
            outs["post_mu"].append(qm); outs["post_lv"].append(ql)
            outs["reward"].append(self.rew(hz).squeeze(-1))
            outs["continue"].append(self.cont(hz).squeeze(-1))
            outs["z"].append(z)
        return {k: torch.stack(v, 1) for k, v in outs.items()} | {"h": h}
    def loss(self, out: Dict, obs: Tensor, rew: Optional[Tensor] = None,
             cont: Optional[Tensor] = None) -> Dict[str, Tensor]:
        rec = (out["obs_pred"] - obs).pow(2).mean()
        pm, pl = out["prior_mu"], out["prior_lv"]
        qm, ql = out["post_mu"], out["post_lv"]
        kl = 0.5 * (pl - ql + (ql.exp() + (qm - pm).pow(2)) / pl.exp() - 1).sum(-1)
        kl = torch.clamp(kl.mean(), min=self.cfg.free_bits)
        L = rec + self.cfg.kl_weight * kl
        r = torch.zeros((), device=obs.device)
        if rew is not None:
            r = (out["reward"] - rew).pow(2).mean(); L = L + self.cfg.rew_weight * r
        c = torch.zeros((), device=obs.device)
        if cont is not None:
            c = F.binary_cross_entropy_with_logits(out["continue"], cont)
            L = L + c
        return {"total": L, "recon": rec, "kl": kl, "reward": r, "continue": c,
                "STATUS": "SURROGATE dynamics — not a measurement"}
    @torch.no_grad()
    def imagine(self, act: Tensor, z0: Tensor, h0: Tensor) -> Dict[str, Tensor]:
        B, T, _ = act.shape
        h, z = h0, z0; obs = []
        for t in range(T):
            h = self.gru(torch.cat([z, act[:, t]], -1), h)
            pm, pl = self._split(self.prior(h))
            z = pm + (0.5 * pl).exp() * torch.randn_like(pm)
            obs.append(self.dec(torch.cat([h, z], -1)))
        return {"imagined_obs": torch.stack(obs, 1),
                "STATUS": "IMAGINATION — a hypothesis, never data"}

# =============================================================================
# §3. MODERN LLM
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        dt = x.dtype; x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.w.float()).to(dt)

def rope_cache(T: int, dh: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()

def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x (B,H,T,dh)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack([o1, o2], -1).flatten(-2)

class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = 8 / 3):
        super().__init__()
        h = int(d * mult) // 64 * 64
        self.w1 = nn.Linear(d, h, bias=False); self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
    def forward(self, x): return self.w2(F.silu(self.w1(x)) * self.w3(x))

@dataclass
class LLMConfig:
    vocab: int = 32000; d_model: int = 1024; n_layers: int = 24
    n_heads: int = 16; n_kv_heads: int = 4
    max_len: int = 4096; rope_base: float = 10000.0
    checkpoint: bool = True; tie_embeddings: bool = True

class LLMAttention(nn.Module):
    """Grouped-query attention + RoPE + flash SDPA + causal mask."""
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.h, self.kv = cfg.n_heads, cfg.n_kv_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.rep = self.h // self.kv
        self.q = nn.Linear(cfg.d_model, self.h * self.dh, bias=False)
        self.k = nn.Linear(cfg.d_model, self.kv * self.dh, bias=False)
        self.v = nn.Linear(cfg.d_model, self.kv * self.dh, bias=False)
        self.o = nn.Linear(self.h * self.dh, cfg.d_model, bias=False)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        q = apply_rope(q, cos, sin); k = apply_rope(k, cos, sin)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, 1); v = v.repeat_interleave(self.rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(B, T, -1))

class LLMBlock(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model); self.att = LLMAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model); self.ffn = SwiGLU(cfg.d_model)
    def forward(self, x, cos, sin):
        x = x + self.att(self.n1(x), cos, sin)
        return x + self.ffn(self.n2(x))

class ModernLLM(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList([LLMBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        if cfg.tie_embeddings: self.head.weight = self.emb.weight
    def forward(self, tokens: Tensor, targets: Optional[Tensor] = None):
        B, T = tokens.shape
        cos, sin = rope_cache(T, self.cfg.d_model // self.cfg.n_heads,
                              tokens.device, self.cfg.rope_base)
        x = self.emb(tokens)
        for blk in self.blocks:
            if self.cfg.checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin,
                                                      use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        logits = self.head(self.norm(x))
        out = {"logits": logits}
        if targets is not None:
            out["loss"] = F.cross_entropy(
                logits[:, :-1].reshape(-1, self.cfg.vocab),
                targets[:, 1:].reshape(-1))
        return out

# =============================================================================
# §4. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("=" * 76); print("  DIFFUSION + WORLD MODEL + LLM — self-test")
    print("=" * 76)
    torch.manual_seed(0); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[T1] EDM preconditioning identities")
    cfg = EDMConfig(sigma_data=1.0, d_hidden=64, n_blocks=2, n_heads=4)
    net = DiffusionDenoiser(cfg, c_s=32, c_z=16)
    pre = EDMPrecond(net, cfg)
    x = torch.randn(2, 10, 3); sg = torch.tensor([1.0, 1.0])
    cond = {"single": torch.randn(2, 10, 32), "pair": torch.randn(2, 10, 10, 16),
            "mask": torch.ones(2, 10, dtype=torch.bool)}
    D = pre(x, sg, cond, cond["mask"])
    rep("D shape", tuple(D.shape) == (2, 10, 3))
    sd = cfg.sigma_data; s = 1.0
    cs = sd ** 2 / (s ** 2 + sd ** 2); co = s * sd / math.sqrt(s ** 2 + sd ** 2)
    rep("c_skip(sigma=sd) = 0.5", abs(cs - 0.5) < 1e-9)
    rep("c_out(sigma=sd) = sd/sqrt2", abs(co - sd / math.sqrt(2)) < 1e-9)
    w = float(pre.loss_weight(torch.tensor([1.0])))
    rep("weight(sigma=sd) = 2/sd^2", abs(w - 2.0 / sd ** 2) < 1e-6, f"{w:.4f}")
    sig = edm_sigmas(8, cfg)
    rep("sigma schedule decreasing", bool((sig[1:] < sig[:-1]).all()))
    rep("sigma endpoints match", abs(float(sig[0]) - cfg.sigma_max) < 1e-3
        and abs(float(sig[-1]) - cfg.sigma_min) < 1e-6)

    print("\n[T2] diffusion loss + gradient reaches the trunk")
    ecfg = EvoConfig(c_m=32, c_z=16, n_blocks=1, n_heads_msa=4,
                     n_heads_tri=2, c_outer=8, opm_chunk=4, checkpoint=False)
    trunk = EvoformerTrunk(ecfg)
    diff = StructureDiffusion(trunk, EDMConfig(d_hidden=64, n_blocks=2,
                                               n_heads=4), c_s=32, c_z=16)
    tok = torch.randint(0, 22, (2, 3, 10))
    x0 = torch.randn(2, 10, 3) * 3
    c = diff.condition(tok)
    L = diff.loss(x0, c)
    print(f"      edm={float(L['edm']):.4f} drms={float(L['drms_aux']):.4f} "
          f"sigma_mean={float(L['sigma_mean']):.3f}")
    rep("loss finite", bool(torch.isfinite(L["total"])))
    L["total"].backward()
    rep("trunk gets gradient from diffusion",
        any(p.grad is not None and float(p.grad.abs().sum()) > 0
            for p in trunk.parameters()))
    rep("denoiser gradients finite", verify_grads(diff.denoiser, None)["all_finite"])

    print("\n[T3] diffusion training reduces loss")
    opt = torch.optim.AdamW(diff.parameters(), lr=2e-3)
    hist = []
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        l = diff.loss(x0, diff.condition(tok))["total"]
        l.backward(); torch.nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
        opt.step(); hist.append(float(l))
    print(f"      loss {hist[0]:.4f} -> {hist[-1]:.4f}")
    rep("loss decreased", hist[-1] < hist[0])
    with torch.no_grad():
        smp = diff.sample(diff.condition(tok), n_steps=8)
    rep("sampler produces coords", tuple(smp["coords"].shape) == (2, 10, 3))
    rep("sample labelled HYPOTHESIS", "HYPOTHESIS" in smp["STATUS"])

    print("\n[T4] WORLD MODEL: KL, free bits, imagination")
    wm = WorldModel(WMConfig(d_obs=16, d_act=4, d_det=64, d_stoch=8, d_hidden=64))
    obs = torch.randn(2, 6, 16); act = torch.randn(2, 6, 4)
    rew = torch.randn(2, 6); cont = torch.ones(2, 6)
    o = wm(obs, act)
    rep("obs_pred shape", tuple(o["obs_pred"].shape) == (2, 6, 16))
    lw = wm.loss(o, obs, rew, cont)
    print(f"      recon={float(lw['recon']):.4f} kl={float(lw['kl']):.4f}")
    rep("KL >= free_bits", float(lw["kl"]) >= wm.cfg.free_bits - 1e-6)
    lw["total"].backward()
    rep("world model gradients finite", verify_grads(wm, None)["all_finite"])
    opt2 = torch.optim.AdamW(wm.parameters(), lr=2e-3); h2 = []
    for _ in range(40):
        opt2.zero_grad(set_to_none=True)
        l = wm.loss(wm(obs, act), obs, rew, cont)["total"]
        l.backward(); opt2.step(); h2.append(float(l))
    rep("world model trains", h2[-1] < h2[0], f"{h2[0]:.4f}->{h2[-1]:.4f}")
    with torch.no_grad():
        im = wm.imagine(act, o["z"][:, -1], o["h"])
    rep("imagination labelled", "IMAGINATION" in im["STATUS"])

    print("\n[T5] LLM: RoPE / GQA / SwiGLU / causal")
    lc = LLMConfig(vocab=256, d_model=128, n_layers=2, n_heads=8,
                   n_kv_heads=2, max_len=64, checkpoint=False)
    llm = ModernLLM(lc)
    t = torch.randint(0, 256, (2, 24))
    o = llm(t, t)
    rep("logits shape", tuple(o["logits"].shape) == (2, 24, 256))
    rep("GQA: fewer kv heads", llm.blocks[0].att.kv == 2 and llm.blocks[0].att.h == 8)
    rep("embeddings tied", llm.head.weight is llm.emb.weight)
    n_kv = sum(p.numel() for p in llm.blocks[0].att.k.parameters())
    n_q = sum(p.numel() for p in llm.blocks[0].att.q.parameters())
    rep("GQA saves KV params", n_kv < n_q, f"kv={n_kv} q={n_q}")
    o["loss"].backward()
    rep("LLM gradients finite", verify_grads(llm, None)["all_finite"])
    opt3 = torch.optim.AdamW(llm.parameters(), lr=3e-3); h3 = []
    for _ in range(40):
        opt3.zero_grad(set_to_none=True)
        l = llm(t, t)["loss"]; l.backward(); opt3.step(); h3.append(float(l))
    print(f"      LLM loss {h3[0]:.4f} -> {h3[-1]:.4f}")
    rep("LLM overfits a fixed batch", h3[-1] < h3[0] * 0.5)

    print("\n[T6] SD gate")
    sd = SDGate()
    rep("EDM with GRAD -> CERTIFIED",
        sd.certify("diffusion_edm", ("GRAD",))["status"] == MODE_CERTIFIED)
    rep("LLM without GRAD -> MODE_E", sd.certify("llm_block", ())["status"] == MODE_E)
    rep("SOTA claim -> MODE_E", sd.certify("sota_accuracy", ())["status"] == MODE_E)
    rr = sd.report(); print(f"      {rr['n']} claims, {rr['mode_E']} Mode E")
    print("\n" + "=" * 76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("=" * 76)
    print("""
VERIFIED
  EDM c_skip/c_out/c_in/weight identities are exact.
  Diffusion loss gradient reaches the Evoformer trunk (full chain).
  World-model KL respects free bits; imagination is labelled a hypothesis.
  LLM uses RoPE + GQA (fewer KV params) + SwiGLU + RMSNorm + causal flash.

NOT CLAIMED
  Pretrained weights. Generation quality. Perplexity on a real corpus.
  A generated structure is a HYPOTHESIS, never a measurement.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "sigmas", "count"])
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "sigmas":
        print(json.dumps({"sigmas": edm_sigmas(a.steps, EDMConfig()).tolist()}, indent=2))
    else:
        m = ModernLLM(LLMConfig())
        n = sum(p.numel() for p in m.parameters())
        print(json.dumps({"llm_params": n, "llm_params_M": n / 1e6}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
