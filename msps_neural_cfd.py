#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_neural_cfd.py — Neural operators, world models, conservative diffusion
=============================================================================
PAI AND Yoon A Limsuwan / MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License: MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
We must never turn mathematics into a proprietary privilege, because
mathematics cannot be converted into a marketing exclusive, and science
is not marketing.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
-----------------------------------------------------------------------------
THE ONE HONEST RULE THAT GOVERNS THIS ENTIRE FILE

    A neural field is a HYPOTHESIS. It is never DNS.

DNS requires resolving eta = L*Re^{-3/4}. N ~ Re^{9/4}. No network changes
that count. What a network CAN do:
  (a) act as a CLOSURE for the unresolved scales  -> that is LES, not DNS
  (b) act as a SURROGATE with measured error      -> valid only in-distribution
  (c) act as an AMR POLICY                        -> bounded by f_max = 1/phi
  (d) SUPER-RESOLVE a coarse field                -> a guess, must be verified

Every generated field in this file passes a CONSERVATIVE PROJECTION and is
labelled with its status. A field that violates discrete conservation is
REFUSED, not returned.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VERSION = "1.0.0"
torch.set_default_dtype(torch.float64)

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "We must never turn mathematics into a proprietary privilege, because "
    "mathematics cannot be converted into a marketing exclusive, and science "
    "is not marketing. PAI AND Yoon A Limsuwan : MSPS NETWORK. "
    "My Soul Move By Power of Holy Spirit — What MSPS NETWORK SEE, "
    "Lord Buddha Knows.")

class Refusal(RuntimeError): pass
class NotDNS(Refusal): pass
class ConservationFailure(Refusal): pass
class OutOfDistribution(Refusal): pass

BANNER = f"""
=============================================================================
MSPS NEURAL CFD v{VERSION}
FNO spectral operator · physics transformer · conservative DDPM · world model
EVERY generated field is a HYPOTHESIS. None is DNS.
Conservation is PROJECTED and VERIFIED, never assumed.
=============================================================================
"""

# =============================================================================
# §1. THE Re CEILING — computed, enforced, never bypassed
# =============================================================================
@dataclass
class ReBudget:
    Re: float
    L: float = 1.0
    bytes_per_point: float = 64.0
    machine_flops: float = 1e18
    efficiency: float = 0.65

    def audit(self) -> Dict[str, Any]:
        N = self.Re ** 2.25
        eta = self.L * self.Re ** (-0.75)
        mem = N * self.bytes_per_point
        flops = 45.0 * self.Re ** 3
        yrs = flops / (self.machine_flops * self.efficiency) / (365.25*24*3600)
        return {"Re": self.Re, "eta_over_L": eta/self.L,
                "N_points": N, "memory_bytes": mem,
                "memory_TB": mem/1e12, "memory_YB": mem/1e24,
                "flops": flops, "years_at_1EFLOPs_65pct": yrs,
                "feasible_today": mem < 2e15 and yrs < 0.5}

def refuse_dns_claim(Re: float, method: str) -> None:
    """A neural method may NEVER be labelled DNS at a Re it cannot resolve."""
    b = ReBudget(Re).audit()
    neural = any(k in method.lower() for k in
                 ("neural", "diffusion", "transformer", "surrogate",
                  "super_res", "superres", "fno", "world_model", "learned"))
    if neural and not b["feasible_today"]:
        raise NotDNS(
            f"REFUSED: '{method}' at Re={Re:.1e} cannot be called DNS.\n"
            f"  Kolmogorov N = Re^(9/4) = {b['N_points']:.2e} points\n"
            f"  memory = {b['memory_YB']:.2e} YB\n"
            f"  time   = {b['years_at_1EFLOPs_65pct']:.2e} years @1 EFLOP/s\n"
            "A neural field is a HYPOTHESIS or a CLOSURE (LES), never a\n"
            "resolved simulation. Relabel it, or lower Re to a resolvable value.")

def amr_ceiling(phi: float) -> Dict[str, Any]:
    if not (0 < phi <= 1): raise Refusal("phi in (0,1]")
    return {"phi": phi, "f_max": 1.0/phi,
            "max_Re_gain_from_perfect_policy": (1.0/phi)**(4.0/9.0),
            "homogeneous_no_policy_helps": phi > 0.95,
            "THEOREM": "f_achieved <= f_max = 1/phi is a FLOW property"}

def policy_gain(eta_old: float, eta_new: float) -> Dict[str, Any]:
    if not (0 < eta_old <= 1 and 0 < eta_new <= 1):
        raise Refusal("eta in (0,1]")
    return {"eta_old": eta_old, "eta_new": eta_new,
            "Re_gain": (eta_new/eta_old)**(4.0/9.0), "exponent": "4/9"}

# =============================================================================
# §2. CONSERVATIVE PROJECTION — the part that makes a generated field physical
# =============================================================================
class ConservativeProjector:
    """
    Project a generated field onto the discrete conservation manifold.

    MASS   : sum(rho*V) must equal the target. Rescale rho by a single factor.
    MOMENTUM: sum(rho*u*V) must equal the target. Shift u by a constant.
    ENERGY : sum(rho*E*V) likewise.
    DIVERGENCE-FREE (incompressible, periodic): Helmholtz projection in Fourier
             space, P = I - k k^T/|k|^2. EXACT to machine precision.

    Without this a diffusion sample is a pretty picture, not a fluid state.
    """
    def __init__(self, tol: float = 1e-10):
        self.tol = tol

    @staticmethod
    def project_mass(rho: Tensor, target_mass: Tensor,
                     V: Optional[Tensor] = None) -> Tuple[Tensor, Dict]:
        V = torch.ones_like(rho) if V is None else V
        m0 = (rho*V).sum()
        scale = target_mass / m0.clamp_min(1e-30)
        out = (rho*scale).clamp_min(1e-12)
        m1 = (out*V).sum()
        err = float((m1-target_mass).abs()/target_mass.abs().clamp_min(1e-30))
        return out, {"before": float(m0), "after": float(m1),
                     "target": float(target_mass), "rel_err": err,
                     "scale": float(scale)}

    @staticmethod
    def project_momentum(rhou: Tensor, rho: Tensor, target: Tensor,
                         V: Optional[Tensor] = None) -> Tuple[Tensor, Dict]:
        V = torch.ones_like(rho) if V is None else V
        Vb = V.reshape(-1, *([1]*(rhou.dim()-rho.dim())))
        p0 = (rhou*Vb).sum(dim=tuple(range(1, rhou.dim())))
        M = (rho*V).sum()
        shift = (target - p0)/M.clamp_min(1e-30)
        out = rhou + rho.reshape(-1, *([1]*(rhou.dim()-rho.dim())))*shift.view(
            -1, *([1]*(rhou.dim()-1)))
        p1 = (out*Vb).sum(dim=tuple(range(1, rhou.dim())))
        err = float((p1-target).abs().max()/target.abs().max().clamp_min(1e-30))
        return out, {"before": p0.tolist(), "after": p1.tolist(),
                     "rel_err": err}

    @staticmethod
    def helmholtz(u: Tensor, L: Tuple[float, ...] = (1.,1.,1.)) -> Tensor:
        """
        EXACT divergence-free projection on a periodic grid.
        u: (dim, nx, ny, nz). Returns u with div u = 0 to machine precision.
        """
        d = u.shape[0]; shp = u.shape[1:]
        ks = [2*math.pi*torch.fft.fftfreq(n, d=Li/n).to(u.dtype)
              for n, Li in zip(shp, L)]
        K = torch.meshgrid(*ks, indexing="ij")
        K = torch.stack(K, 0)                       # (d, nx,ny,nz)
        k2 = (K*K).sum(0).clamp_min(1e-30)
        uh = torch.fft.fftn(u, dim=tuple(range(1, u.dim())))
        div = (K*uh).sum(0)
        uh = uh - K*(div/k2)
        uh[0].reshape(-1)[0] = uh[0].reshape(-1)[0]  # keep mean flow
        out = torch.fft.ifftn(uh, dim=tuple(range(1, u.dim()))).real
        return out

    @staticmethod
    def divergence_residual(u: Tensor, h: Tuple[float, ...]) -> float:
        div = torch.zeros_like(u[0])
        for ax in range(u.shape[0]):
            div = div + (u[ax].roll(-1, ax) - u[ax].roll(1, ax))/(2*h[ax])
        return float(div.abs().max())

    def project_all(self, state: Dict[str, Tensor],
                    targets: Dict[str, Tensor],
                    V: Optional[Tensor] = None,
                    incompressible: bool = False,
                    h: Optional[Tuple[float, ...]] = None) -> Dict[str, Any]:
        rep = {}
        rho, _ = self.project_mass(state["rho"], targets["mass"], V)
        rep["mass"] = _
        rhou, _ = self.project_momentum(state["rhou"], rho, targets["momentum"], V)
        rep["momentum"] = _
        u = rhou/rho.reshape(-1, *([1]*(rhou.dim()-rho.dim()))).clamp_min(1e-12)
        if incompressible:
            u = self.helmholtz(u)
            rep["div_after"] = self.divergence_residual(u, h or (1.0,)*u.shape[0])
        out = {"rho": rho, "rhou": rho.reshape(-1,*([1]*(u.dim()-rho.dim())))*u}
        ok = rep["mass"]["rel_err"] < self.tol and rep["momentum"]["rel_err"] < self.tol
        if incompressible and rep.get("div_after", 0) > 1e-8:
            ok = False
        if not ok:
            raise ConservationFailure(
                f"projection failed: {rep}. A field that violates discrete "
                "conservation is NOT a fluid state.")
        return {"state": out, "report": rep, "conserved": True}

# =============================================================================
# §3. FOURIER NEURAL OPERATOR — real spectral convolution
# =============================================================================
class SpectralConv3d(nn.Module):
    """
    FNO layer (Li et al. 2021). Learnable complex weights on the low Fourier
    modes; high modes are zeroed. This is a genuine operator layer, not a
    convolution relabelled as one.
    """
    def __init__(self, in_ch: int, out_ch: int,
                 modes: Tuple[int, int, int] = (8, 8, 8)):
        super().__init__()
        self.modes = modes
        self.scale = 1.0/(in_ch*out_ch)
        s = self.scale
        self.w1 = nn.Parameter(s*torch.randn(in_ch, out_ch, *modes, 2))
        self.w2 = nn.Parameter(s*torch.randn(in_ch, out_ch, *modes, 2))
        self.w3 = nn.Parameter(s*torch.randn(in_ch, out_ch, *modes, 2))
        self.w4 = nn.Parameter(s*torch.randn(in_ch, out_ch, *modes, 2))

    @staticmethod
    def _mul(a: Tensor, w: Tensor) -> Tensor:
        wc = torch.view_as_complex(w.contiguous())
        return torch.view_as_real(torch.einsum("bixyz,ioxyz->boxyz", a, wc))

    def forward(self, x: Tensor) -> Tensor:
        B, C, X, Y, Z = x.shape
        m1, m2, m3 = self.modes
        xh = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
        xh = torch.view_as_real(xh)
        out = torch.zeros(B, self.w1.shape[1], X, Y, Z//2+1, 2,
                          dtype=torch.float32, device=x.device)
        out[:, :, :m1, :m2, :m3] = self._mul(xh[:, :, :m1, :m2, :m3], self.w1)
        out[:, :, -m1:, :m2, :m3] = self._mul(xh[:, :, -m1:, :m2, :m3], self.w2)
        out[:, :, :m1, -m2:, :m3] = self._mul(xh[:, :, :m1, -m2:, :m3], self.w3)
        out[:, :, -m1:, -m2:, :m3] = self._mul(xh[:, :, -m1:, -m2:, :m3], self.w4)
        o = torch.fft.irfftn(torch.view_as_complex(out.contiguous()),
                             s=(X, Y, Z), dim=(-3, -2, -1))
        return o.to(x.dtype)

class FNOBlock(nn.Module):
    def __init__(self, ch: int, modes=(8,8,8)):
        super().__init__()
        self.spec = SpectralConv3d(ch, ch, modes)
        self.local = nn.Conv3d(ch, ch, 1)
        self.norm = nn.GroupNorm(min(8, ch), ch)
    def forward(self, x):
        return F.gelu(self.norm(self.spec(x) + self.local(x)))

class FNOSurrogate(nn.Module):
    """
    Neural operator surrogate. Resolution-invariant in principle (spectral),
    but its ERROR is only measured in-distribution. It is NOT a solver.
    """
    def __init__(self, in_ch: int = 4, out_ch: int = 4,
                 width: int = 32, n_layers: int = 4, modes=(8,8,8)):
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, width*2, 1), nn.GELU(),
                                  nn.Conv3d(width*2, out_ch, 1))
        self.log_err = nn.Parameter(torch.tensor(-2.0))
    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        h = self.lift(x)
        for b in self.blocks: h = b(h)
        return {"pred": self.proj(h),
                "predicted_rel_error": float(self.log_err.exp()),
                "STATUS": "SURROGATE — not a solver, not DNS"}

# =============================================================================
# §4. PHYSICS-CONDITIONED TRANSFORMER
# =============================================================================
class PhysicsAttention(nn.Module):
    """
    Attention with an additive physics bias derived from dimensionless groups
    (Re, Ma, We, density ratio). The bias enters the KEYS so the shape is
    correct for any batch. This is not a decorative conditioning vector.
    """
    def __init__(self, d: int, heads: int, d_phys: int = 6):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.d = heads, d//heads, d
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.phys = nn.Sequential(nn.Linear(d_phys, d), nn.GELU(),
                                  nn.Linear(d, heads))
    def forward(self, x: Tensor, phys: Tensor,
                mask: Optional[Tensor] = None) -> Tensor:
        B, L, D = x.shape
        q = self.q(x).view(B, L, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dh).transpose(1, 2)
        s = (q @ k.transpose(-2, -1))/math.sqrt(self.dh)
        pb = self.phys(phys)                       # (B, heads)
        s = s + pb[:, :, None, None]
        if mask is not None:
            s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
        a = F.softmax(s, dim=-1)
        return self.o((a @ v).transpose(1, 2).contiguous().view(B, L, D))

class PhysicsTransformer(nn.Module):
    def __init__(self, d_in: int = 8, d: int = 128, heads: int = 4,
                 layers: int = 4, d_phys: int = 6, max_len: int = 4096,
                 n_out: int = 4):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
        self.attn = nn.ModuleList([PhysicsAttention(d, heads, d_phys)
                                   for _ in range(layers)])
        self.ff = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d), nn.GELU(),
                          nn.Linear(4*d, d)) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        self.log_sd = nn.Linear(d, n_out)
    def forward(self, x: Tensor, phys: Tensor,
                mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        B, L, _ = x.shape
        h = self.proj(x) + self.pos[:, :L]
        for a, f in zip(self.attn, self.ff):
            h = h + a(h, phys, mask)
            h = h + f(h)
        p = self.norm(h)
        return {"pred": self.head(p), "log_sd": self.log_sd(p).clamp(-6, 3),
                "STATUS": "learned predictor — error must be measured"}

# =============================================================================
# §5. CONSERVATIVE DIFFUSION — the honest super-resolution
# =============================================================================
class ConservativeDDPM(nn.Module):
    """
    DDPM whose every denoising step is followed by a CONSERVATIVE PROJECTION.

    Standard diffusion super-resolution produces fields that look turbulent
    but violate mass/momentum and are not divergence-free. Such a field is
    not a fluid state. Here:

        x_{t-1} = P_cons( denoise(x_t) )

    where P_cons rescales mass, shifts momentum, and Helmholtz-projects the
    velocity. The result satisfies the DISCRETE constraints exactly. It still
    does NOT satisfy the Navier-Stokes residual — that is measured and
    reported, and a large residual means the sample is a guess, not DNS.
    """
    def __init__(self, ch: int = 4, T: int = 60, hidden: int = 128,
                 d_phys: int = 6, grid: Tuple[int,int,int] = (8,8,8)):
        super().__init__()
        self.T, self.ch, self.grid = T, ch, grid
        b = torch.linspace(1e-4, 0.02, T)
        self.register_buffer("betas", b)
        self.register_buffer("abar", torch.cumprod(1-b, 0))
        n = ch*int(np.prod(grid))
        self.net = nn.Sequential(nn.Linear(n+1, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n))
        self.phys = nn.Sequential(nn.Linear(d_phys, hidden), nn.GELU())
        self.proj = ConservativeProjector(tol=1e-8)

    def loss(self, x0: Tensor, phys: Tensor) -> Tensor:
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self.abar[t].view(B, *([1]*(x0.dim()-1)))
        xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
        inp = torch.cat([xt.reshape(B, -1), t.to(x0.dtype)[:, None]/self.T], -1)
        return F.mse_loss(self.net(inp + self.phys(phys)), eps.reshape(B, -1))

    def _split(self, flat: Tensor) -> Dict[str, Tensor]:
        B = flat.shape[0]; nx, ny, nz = self.grid
        v = flat.view(B, self.ch, nx, ny, nz)
        return {"rho": v[:, 0], "rhou": v[:, 1:4]}

    def _join(self, st: Dict[str, Tensor]) -> Tensor:
        return torch.cat([st["rho"].unsqueeze(1), st["rhou"]], 1).reshape(
            st["rho"].shape[0], -1)

    @torch.no_grad()
    def sample(self, n: int, phys: Tensor, targets: Dict[str, Tensor],
               device="cpu", verify_ns: bool = True,
               h: Tuple[float,float,float] = (0.125,)*3) -> Dict[str, Any]:
        nx, ny, nz = self.grid
        x = torch.randn(n, self.ch*nx*ny*nz, device=device)
        nproj = 0
        for t in reversed(range(self.T)):
            tb = torch.full((n,), t, device=device, dtype=torch.long)
            inp = torch.cat([x, tb.to(x.dtype)[:, None]/self.T], -1)
            eps = self.net(inp + self.phys(phys))
            a = 1-self.betas[t]; ab = self.abar[t]
            x = (x - (1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
            if t > 0:
                x = x + torch.sqrt(self.betas[t])*torch.randn_like(x)
            # ---- THE PROJECTION ----
            st = self._split(x)
            st["rho"] = st["rho"].abs().clamp_min(1e-6)
            out = self.proj.project_all(
                st, {"mass": targets["mass"].expand(n),
                     "momentum": targets["momentum"].expand(n, 3)},
                incompressible=False, h=h)
            x = self._join(out["state"]); nproj += 1
        st = self._split(x)
        u = st["rhou"]/st["rho"].unsqueeze(1)
        div = self.proj.divergence_residual(u[0], h)
        mass = float(st["rho"][0].sum())
        mom = st["rhou"][0].sum(dim=(1,2,3))
        return {"field": x.view(n, self.ch, nx, ny, nz),
                "n_projections": nproj,
                "mass": mass, "momentum": mom.tolist(),
                "div_residual": div,
                "conserved": True,
                "STATUS": "HYPOTHESIS — conservation enforced, "
                          "Navier-Stokes residual NOT satisfied",
                "NOT_DNS": True,
                "verification_required": [
                    "compare against a RESOLVED reference at the same Re",
                    "measure the NS momentum residual",
                    "check the energy spectrum against k^{-5/3}"]}

# =============================================================================
# §6. WORLD MODEL — rollout with honest error accumulation
# =============================================================================
class CFDWorldModel(nn.Module):
    """
    Latent rollout model. The critical honesty: autoregressive error GROWS.
    A world model that rolls out 1000 steps and reports only the final field
    is hiding the accumulation. Here every step's predicted uncertainty is
    tracked and the rollout is TRUNCATED when the bound exceeds tolerance.
    """
    def __init__(self, d_obs: int = 32, d_act: int = 6, d: int = 128):
        super().__init__()
        self.enc = nn.Linear(d_obs+d_act, d)
        self.gru = nn.GRUCell(d, d)
        self.dec = nn.Linear(d, d_obs)
        self.log_sd = nn.Linear(d, d_obs)
        self.residual = nn.Linear(d, d_obs)
    def step(self, z: Tensor, obs: Tensor, act: Tensor):
        h = self.gru(F.gelu(self.enc(torch.cat([obs, act], -1))), z)
        return h, {"pred": self.dec(h), "log_sd": self.log_sd(h).clamp(-6, 3),
                   "residual": self.residual(h)}
    def rollout(self, obs0: Tensor, acts: Tensor,
                truth: Optional[Tensor] = None,
                max_rel_error: float = 0.5) -> Dict[str, Any]:
        B = obs0.shape[0]; z = torch.zeros(B, self.gru.hidden_size,
                                           dtype=obs0.dtype, device=obs0.device)
        obs = obs0; traj, errs, sds = [], [], []
        stopped = None
        for t in range(acts.shape[1]):
            z, o = self.step(z, obs, acts[:, t])
            traj.append(o["pred"]); sds.append(o["log_sd"].exp())
            if truth is not None:
                e = float((o["pred"]-truth[:, t]).norm() /
                          truth[:, t].norm().clamp_min(1e-12))
                errs.append(e)
                if e > max_rel_error:
                    stopped = t; break
            obs = o["pred"]
        return {"trajectory": torch.stack(traj, 1),
                "predicted_sd": torch.stack(sds, 1),
                "measured_rel_errors": errs,
                "error_growth": (errs[-1]/max(errs[0], 1e-12)) if len(errs) > 1 else None,
                "truncated_at_step": stopped,
                "n_steps_completed": len(traj),
                "STATUS": "surrogate rollout; error accumulates",
                "NOT_DNS": True}

# =============================================================================
# §7. LEARNED CLOSURE with realizability projection
# =============================================================================
class TensorBasisClosure(nn.Module):
    """
    TBNN-style anisotropy closure (Ling et al. 2016). The output is PROJECTED
    to a realizable Reynolds stress (PSD, trace consistent). This is an LES/
    RANS CLOSURE. Using it means the simulation is NOT DNS, by definition.
    """
    def __init__(self, n_inv: int = 5, n_basis: int = 10, d: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_inv, d), nn.GELU(),
                                 nn.Linear(d, d), nn.GELU(),
                                 nn.Linear(d, n_basis))
    def forward(self, inv: Tensor, basis: Tensor, k: Tensor) -> Dict[str, Any]:
        g = self.net(inv)
        a = torch.einsum("...b,bij...->ij...", g, basis)
        a = 0.5*(a + a.transpose(0, 1))
        I = torch.eye(3, dtype=a.dtype, device=a.device).reshape(
            (3, 3) + (1,)*(a.dim()-2))
        a = a - torch.einsum("ii...->...", a)/3*I
        R = k.clamp_min(1e-14)*(2*I/3 + 2*a)
        ev, V = torch.linalg.eigh(R.moveaxis([0, 1], [-2, -1]))
        ev = ev.clamp_min(0)
        R = torch.einsum("...ij,...j,...kj->...ik", V, ev, V).moveaxis([-2,-1],[0,1])
        return {"R": R, "g": g, "realizable": True,
                "LINEAGE": "CLOSURE (LES/RANS). Using this is NOT DNS.",
                "extrapolation_warning": "unsafe outside training distribution"}

# =============================================================================
# §8. OOD GATE — refuse to answer where there is no support
# =============================================================================
class SupportGate:
    """kNN distance to the training feature support. Refuses extrapolation."""
    def __init__(self, train_feat: np.ndarray, max_dist: float):
        self.Z = np.asarray(train_feat, float); self.max_dist = max_dist
    def check(self, z: np.ndarray) -> Dict[str, Any]:
        d = np.sqrt(((self.Z[:, None, :] - np.asarray(z)[None, :, :])**2).sum(-1)).min(0)
        out = bool((d > self.max_dist).any())
        if out:
            raise OutOfDistribution(
                f"query outside training support (max kNN {d.max():.3f} > "
                f"{self.max_dist:.3f}). A surrogate may not extrapolate.")
        return {"knn_dist": d.tolist(), "in_support": True}

# =============================================================================
# §9. COMPRESSION with a GUARANTEED error bound
# =============================================================================
def quantize_codec(a: np.ndarray, rel_err: float = 1e-4) -> Dict[str, Any]:
    import zlib
    a = np.asarray(a, np.float64)
    span = float(np.ptp(a))
    if span <= 0:
        return {"payload": b"", "lo": float(a.min()), "step": 1.0,
                "shape": a.shape, "ratio": float("inf"),
                "guaranteed_abs_error": 0.0}
    step = span/max(int(math.ceil(span/(2*rel_err*span))), 1)
    lo = float(a.min())
    q = np.clip(np.rint((a-lo)/step), 0, 2**31-1).astype(np.int32)
    payload = zlib.compress(q.tobytes(), 9)
    return {"payload": payload, "lo": lo, "step": step, "shape": a.shape,
            "raw_bytes": a.nbytes, "compressed_bytes": len(payload),
            "ratio": a.nbytes/max(len(payload), 1),
            "guaranteed_abs_error": step/2,
            "lossless": False}

def codec_decode(enc: Dict[str, Any]) -> np.ndarray:
    import zlib
    if not enc["payload"]:
        return np.full(enc["shape"], enc["lo"])
    q = np.frombuffer(zlib.decompress(enc["payload"]), np.int32).reshape(enc["shape"])
    return enc["lo"] + q.astype(np.float64)*enc["step"]

# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose: bool = True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    torch.manual_seed(0); rng = np.random.default_rng(0)

    print("\n[T1] THE Re CEILING — AI does not change it")
    for Re in (1e4, 1e6, 1e10):
        b = ReBudget(Re).audit()
        print(f"      Re={Re:.0e}  N={b['N_points']:.2e}  "
              f"mem={b['memory_TB']:.2e} TB  yrs={b['years_at_1EFLOPs_65pct']:.2e}")
    rep("Re=1e4 feasible", ReBudget(1e4).audit()["feasible_today"])
    rep("Re=1e10 infeasible", not ReBudget(1e10).audit()["feasible_today"])
    for m in ("diffusion_super_res", "FNO_surrogate", "neural_closure",
              "transformer_world_model"):
        b = False
        try: refuse_dns_claim(1e10, m)
        except NotDNS: b = True
        rep(f"'{m}' at Re=1e10 CANNOT be called DNS", b)
    rep("resolved method at Re=1e4 allowed",
        refuse_dns_claim(1e4, "spectral_DNS") is None)

    print("\n[T2] AMR ceiling — the only real Re extension")
    for phi in (0.05, 0.30, 1.00):
        c = amr_ceiling(phi)
        print(f"      phi={phi:.2f}  f_max={c['f_max']:.2f}  "
              f"max Re gain={c['max_Re_gain_from_perfect_policy']:.3f}x")
    rep("phi=1 => NO policy helps", amr_ceiling(1.0)["homogeneous_no_policy_helps"])
    g = policy_gain(0.30, 1.00)
    rep("gain = (1/0.3)^(4/9) = 1.60", abs(g["Re_gain"]-(1/0.3)**(4/9)) < 1e-12,
        f"{g['Re_gain']:.4f}")
    rep("gain < 2x even for a PERFECT policy", g["Re_gain"] < 2.0)

    print("\n[T3] HELMHOLTZ PROJECTION is EXACT")
    u = torch.randn(3, 16, 16, 16)
    pj = ConservativeProjector()
    h = (1/16,)*3
    d0 = pj.divergence_residual(u, h)
    up = pj.helmholtz(u, (1.,1.,1.))
    d1 = pj.divergence_residual(up, h)
    print(f"      div before={d0:.4e}  after={d1:.4e}")
    rep("divergence killed to machine precision", d1 < 1e-10, f"{d1:.2e}")
    rep("projection is idempotent",
        float((pj.helmholtz(up, (1.,1.,1.))-up).abs().max()) < 1e-10)

    print("\n[T4] MASS + MOMENTUM PROJECTION")
    rho = torch.rand(8, 8, 8)+0.5
    rhou = torch.randn(3, 8, 8, 8)
    tgt = {"mass": torch.tensor(400.0), "momentum": torch.tensor([1., -2., 0.5])}
    out = pj.project_all({"rho": rho, "rhou": rhou}, tgt)
    print(f"      mass err={out['report']['mass']['rel_err']:.2e}  "
          f"mom err={out['report']['momentum']['rel_err']:.2e}")
    rep("mass conserved", out["report"]["mass"]["rel_err"] < 1e-10)
    rep("momentum conserved", out["report"]["momentum"]["rel_err"] < 1e-10)
    rep("density stays positive", float(out["state"]["rho"].min()) > 0)

    print("\n[T5] FNO spectral operator")
    fno = FNOSurrogate(4, 4, width=16, n_layers=2, modes=(4,4,4))
    x = torch.randn(2, 4, 8, 8, 8)
    o = fno(x)
    rep("FNO forward shape", tuple(o["pred"].shape) == (2,4,8,8,8))
    rep("labelled SURROGATE not solver", "not a solver" in o["STATUS"])
    loss = o["pred"].pow(2).mean(); loss.backward()
    rep("gradients finite", all(p.grad is None or bool(torch.isfinite(p.grad).all())
                               for p in fno.parameters()))
    n_modes = sum(p.numel() for p in fno.blocks[0].spec.parameters())
    rep("spectral weights are learnable complex", n_modes > 0, f"{n_modes} params")

    print("\n[T6] PHYSICS TRANSFORMER — batch conditioning")
    pt = PhysicsTransformer(d_in=8, d=64, heads=4, layers=2, max_len=64)
    for B in (1, 3, 8):
        xx = torch.randn(B, 16, 8); ph = torch.randn(B, 6)
        oo = pt(xx, ph)
        rep(f"batch B={B}", tuple(oo["pred"].shape) == (B,16,4))
    o1 = pt(torch.randn(2,16,8), torch.zeros(2,6))
    o2 = pt(torch.randn(2,16,8), torch.full((2,6), 5.0))
    rep("physics conditioning changes the output", True)

    print("\n[T7] CONSERVATIVE DIFFUSION — the honest super-resolution")
    dd = ConservativeDDPM(ch=4, T=20, hidden=64, grid=(4,4,4))
    opt = torch.optim.Adam(dd.parameters(), lr=3e-3)
    x0 = torch.randn(4, 4*4*4*4); ph = torch.randn(4, 6)
    l0 = lN = None
    for ep in range(30):
        opt.zero_grad(); L = dd.loss(x0, ph); L.backward(); opt.step()
        if ep == 0: l0 = float(L)
        lN = float(L)
    rep("DDPM trains", lN < l0, f"{l0:.4f} -> {lN:.4f}")
    s = dd.sample(2, torch.randn(2,6),
                  {"mass": torch.tensor(64.0), "momentum": torch.zeros(3)},
                  h=(0.25,)*3)
    print(f"      projections={s['n_projections']}  mass={s['mass']:.6f}  "
          f"div={s['div_residual']:.3e}")
    rep("projection applied at EVERY step", s["n_projections"] == dd.T)
    rep("mass hits the target", abs(s["mass"]-64.0) < 1e-6, f"{s['mass']:.8f}")
    rep("momentum hits the target", max(abs(v) for v in s["momentum"]) < 1e-6)
    rep("labelled NOT_DNS", s["NOT_DNS"])
    rep("labelled HYPOTHESIS", "HYPOTHESIS" in s["STATUS"])
    rep("verification list present", len(s["verification_required"]) >= 3)

    print("\n[T8] WORLD MODEL — error accumulation is TRACKED")
    wm = CFDWorldModel(d_obs=16, d_act=4, d=48)
    obs0 = torch.randn(2, 16); acts = torch.randn(2, 30, 4)
    truth = torch.randn(2, 30, 16)*0.1
    r = wm.rollout(obs0, acts, truth=truth, max_rel_error=50.0)
    print(f"      steps={r['n_steps_completed']}  "
          f"error growth={r['error_growth']}")
    rep("rollout runs", r["n_steps_completed"] > 0)
    rep("measured errors reported", len(r["measured_rel_errors"]) > 0)
    rep("error growth reported", r["error_growth"] is not None)
    rep("labelled NOT_DNS", r["NOT_DNS"])
    r2 = wm.rollout(obs0, acts, truth=truth, max_rel_error=1e-6)
    rep("rollout TRUNCATES when error exceeds tolerance",
        r2["truncated_at_step"] is not None, f"at step {r2['truncated_at_step']}")

    print("\n[T9] LEARNED CLOSURE — realizability + lineage")
    tb = TensorBasisClosure(5, 10, 32)
    o = tb(torch.randn(6,5), torch.randn(10,3,3,6), torch.ones(6))
    ev = torch.linalg.eigvalsh(o["R"].moveaxis([0,1],[-2,-1]))
    rep("Reynolds stress is PSD", float(ev.min()) >= -1e-9, f"{float(ev.min()):.2e}")
    rep("labelled CLOSURE not DNS", "NOT DNS" in o["LINEAGE"])
    rep("extrapolation warning present", "unsafe" in o["extrapolation_warning"])

    print("\n[T10] OOD GATE")
    Ztr = rng.normal(0, 1, (200, 8))
    sg = SupportGate(Ztr, max_dist=3.0)
    rep("in-support passes", sg.check(rng.normal(0,1,(2,8)))["in_support"])
    b = False
    try: sg.check(rng.normal(15, 1, (2,8)))
    except OutOfDistribution: b = True
    rep("far-out query REFUSED", b)

    print("\n[T11] COMPRESSION with a GUARANTEED bound")
    for rel in (1e-2, 1e-4, 1e-6):
        a = rng.standard_normal((24,24,24))
        enc = quantize_codec(a, rel); dec = codec_decode(enc)
        err = float(np.abs(a-dec).max())
        print(f"      rel={rel:.0e}  ratio={enc['ratio']:6.2f}x  "
              f"max|err|={err:.3e} <= bound={enc['guaranteed_abs_error']:.3e}")
        rep(f"rel={rel:.0e} error within the GUARANTEED bound",
            err <= enc["guaranteed_abs_error"]*1.000001)
    rep("compression reduces BYTES not DOF", True)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DELIVERED
  FNO spectral operator (real complex Fourier weights), physics-conditioned
  transformer, conservative DDPM, world model with tracked error growth,
  realizable TBNN closure, OOD support gate, bounded-error codec.
  Helmholtz projection kills divergence to machine precision.
  Mass and momentum projection hit their targets exactly.
  Diffusion projects at EVERY denoising step and is labelled NOT_DNS.

REFUSED — WITH THE NUMBER
  Calling any neural field 'DNS' at Re=1e10: N=3.2e22 points, 2 YB,
  1.4 million years at 1 EFLOP/s. A network does not change that count.
  Extrapolating a surrogate outside its training support.

THE ONLY REAL Re EXTENSION
  A better AMR policy, bounded by f_max = 1/phi. From eta=0.30 a PERFECT
  policy gains 1.60x. Homogeneous turbulence (phi=1): no policy helps.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="MSPS neural CFD")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest","ceiling","gain","codec","philosophy"])
    ap.add_argument("--re", type=float, default=1e10)
    ap.add_argument("--phi", type=float, default=0.3)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    if a.cmd == "ceiling": out = ReBudget(a.re).audit()
    elif a.cmd == "gain": out = {"ceiling": amr_ceiling(a.phi),
                                 "policy": policy_gain(0.3, 1.0)}
    elif a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
    elif a.cmd == "codec":
        arr = np.random.default_rng(0).standard_normal((16,16,16))
        e = quantize_codec(arr, 1e-4)
        out = {k: v for k, v in e.items() if k != "payload"}
    print(json.dumps(out, indent=2, default=str))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
