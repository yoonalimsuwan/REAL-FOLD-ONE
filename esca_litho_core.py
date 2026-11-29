#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
esca_litho_core.py — corrected mathematics shared by the v3 litho/AMR/AI modules.

FIXES CARRIED HERE (each with a falsifying test in its consumer):
  C1  RLS SIGN.  Z = LWR^2 * hp^3 * dose = const  =>  LWR = C/sqrt(hp^3 * dose).
      v2 had LWR = C*sqrt(hp^3/dose), which makes LWR IMPROVE as hp shrinks
      (wrong physics) and gives Z = C^2 hp^6 (not constant).
  C2  ZERNIKE.  Proper R_n^m with the Noll (n,m) mapping. v2 used a mod-7
      lookup table, so j=7 returned piston instead of R_3^1 = 3rho^3-2rho.
  C3  DOOB vs GAUSSIAN defect bound. ESCA K8 / Remark 18.5 REPLACES
      2exp(-delta^2/(8 G0^2 eps)) by the PROVED Doob form
      q(eps) = 4 G0^2 eps / delta^2. With G0^2 = 1/N (shot noise), eps = 1,
      delta = c (dimensionless): q_Doob = 4/(N c^2).
      For q = 1e-9, c = 0.5: N_Doob = 1.6e10 vs N_Gauss = 685  (2.3e7 x).
      The Gaussian form is retained but labelled UNPROVED.
  C4  COMPLEX FISHER. For y = B c + n with complex c and circular noise the
      REAL Fisher on (Re c, Im c) is (2/sigma^2)[[ReG,-ImG],[ImG,ReG]],
      a 2n x 2n matrix. v2 used the n x n complex Gram.
  C5  SIGMA ESTIMATION. sigma must be ESTIMATED (MAD of the 2nd difference),
      never asserted after rescaling.
  C6  SMOOTH RESIST for gradients. A hard threshold has zero derivative, so
      any "adjoint" through it is identically zero. Sigmoid proxy is required.
"""
from __future__ import annotations
import math, json, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VERSION = "1.0.0"
MODE_CERTIFIED, MODE_E = "CERTIFIED", "UNCERTAINTY_RETAINED"
PI = math.pi
H_PLANCK = 6.62607015e-34; C_LIGHT = 2.99792458e8; EV_J = 1.602176634e-19

class Refusal(RuntimeError): pass
class NotIdentifiable(Refusal): pass
class UnprovedBound(Refusal): pass

# =============================================================================
# §1. C1 — RLS WITH THE CORRECT SIGN
# =============================================================================
def rls_lwr(hp_nm:float, dose_mJ_cm2:float, C:float=1.0) -> Dict[str,Any]:
    """
    LWR^2 * hp^3 * dose = C^2   =>   LWR = C / sqrt(hp^3 * dose).
    Smaller half-pitch => LARGER LWR (worse). This is the RLS trade-off.
    """
    if hp_nm <= 0 or dose_mJ_cm2 <= 0: raise Refusal("hp, dose > 0")
    lwr = C/math.sqrt(hp_nm**3 * dose_mJ_cm2)
    return {"half_pitch_nm":hp_nm, "dose_mJ_cm2":dose_mJ_cm2,
            "lwr_3sigma_nm":lwr, "C_RLS":C,
            "Z_factor":lwr**2 * hp_nm**3 * dose_mJ_cm2,
            "Z_should_equal_C2":C*C,
            "scaling":"LWR ~ (hp^3 * dose)^(-1/2)",
            "STATUS":"scaling model; C_RLS must be measured per resist"}

def rls_lwr_WRONG_v2(hp_nm:float, dose:float, C:float=1.0) -> Dict[str,Any]:
    lwr = C*math.sqrt(hp_nm**3/dose)
    return {"lwr_3sigma_nm":lwr,
            "Z_factor":lwr**2*hp_nm**3*dose,
            "WARNING":"INVERTED: LWR improves as hp shrinks; Z = C^2 hp^6"}

def rls_constancy_check(C:float=1.0) -> Dict[str,Any]:
    """A falsifying test: Z must be CONSTANT across hp and dose."""
    grid = [(hp,d) for hp in (8.,12.,16.,24.,32.) for d in (20.,30.,45.)]
    z_new = [rls_lwr(hp,d,C)["Z_factor"] for hp,d in grid]
    z_old = [rls_lwr_WRONG_v2(hp,d,C)["Z_factor"] for hp,d in grid]
    def spread(v): return (max(v)-min(v))/max(np.mean(v),1e-30)
    return {"Z_correct_spread":float(spread(z_new)),
            "Z_v2_spread":float(spread(z_old)),
            "correct_constant":spread(z_new) < 1e-12,
            "v2_not_constant":spread(z_old) > 1.0,
            "lwr_at_8nm_over_16nm_correct":
                rls_lwr(8.,30.,C)["lwr_3sigma_nm"]/rls_lwr(16.,30.,C)["lwr_3sigma_nm"],
            "lwr_at_8nm_over_16nm_v2":
                rls_lwr_WRONG_v2(8.,30.,C)["lwr_3sigma_nm"]/
                rls_lwr_WRONG_v2(16.,30.,C)["lwr_3sigma_nm"]}

# =============================================================================
# §2. C2 — PROPER ZERNIKE R_n^m + NOLL MAPPING
# =============================================================================
def noll_to_nm(j:int) -> Tuple[int,int]:
    """Standard Noll index j>=1 -> (n,m)."""
    if j < 1: raise Refusal("Noll j >= 1")
    n = 0
    while (n+1)*(n+2)//2 < j: n += 1
    p = j - n*(n+1)//2 - 1
    ms = [m for m in range(n%2, n+1, 2)]
    if n % 2 == 0: ms = [0]+[s for m in ms if m>0 for s in (-m,m)]
    else: ms = [s for m in ms for s in (-m,m)]
    ms = sorted(set(ms), key=lambda m:(abs(m), m))
    # Noll ordering: |m| ascending, sign by parity of j
    cand = sorted(ms, key=lambda m: abs(m))
    m = cand[p % len(cand)]
    if m != 0:
        m = abs(m) if (j % 2 == 0) else -abs(m)
    return n, m

def zernike_radial_nm(n:int, m:int, rho:np.ndarray) -> np.ndarray:
    """R_n^m(rho) = sum_{k=0}^{(n-|m|)/2} (-1)^k (n-k)! /
       (k! ((n+|m|)/2-k)! ((n-|m|)/2-k)!) rho^{n-2k}."""
    m = abs(m)
    if (n-m) % 2 or n < m: return np.zeros_like(rho)
    out = np.zeros_like(rho, dtype=float)
    for k in range((n-m)//2 + 1):
        c = ((-1)**k * math.factorial(n-k) /
             (math.factorial(k)*math.factorial((n+m)//2-k)
              *math.factorial((n-m)//2-k)))
        out += c*rho**(n-2*k)
    return out

def zernike_radial(j:int, rho:np.ndarray) -> np.ndarray:
    """Noll-indexed radial polynomial. v2's mod-7 table is REPLACED."""
    n, m = noll_to_nm(max(1,int(j)))
    return zernike_radial_nm(n, m, np.asarray(rho,float))

def zernike_wrong_v2(j:int, rho:np.ndarray) -> np.ndarray:
    R = {0:np.ones_like(rho),1:rho,2:2*rho**2-1,3:rho**3,
         4:6*rho**4-6*rho**2+1,5:rho**2,6:rho**4}
    return R.get(abs(j)%7, rho**abs(j))

# =============================================================================
# §3. C3 — DOOB (PROVED) vs GAUSSIAN (UNPROVED) DEFECT BOUND
# =============================================================================
def doob_defect_q(N_photons:float, delta_rel:float, eps:float=1.0) -> float:
    """q = 4 G0^2 eps / delta^2 with G0^2 = 1/N (relative shot noise)."""
    if N_photons <= 0 or delta_rel <= 0: raise Refusal("N, delta > 0")
    return 4.0*eps/(N_photons*delta_rel**2)

def gauss_defect_q_UNPROVED(N_photons:float, delta_rel:float) -> float:
    """2 exp(-delta^2 N/8). ESCA Remark 18.5: NOT proved for adapted integrands."""
    return 2.0*math.exp(-delta_rel**2*N_photons/8.0)

def photons_for_q(q:float, delta_rel:float=0.5, bound:str="doob") -> Dict[str,Any]:
    if not (0 < q < 1): raise Refusal("q in (0,1)")
    if bound == "doob":
        N = 4.0/(q*delta_rel**2)
        return {"bound":"doob", "proved":True, "photons_required":N,
                "theorem":"ESCA Prop 18.4 / K8", "q_target":q,
                "delta_rel":delta_rel}
    if bound == "gaussian":
        N = 8.0/delta_rel**2*math.log(2.0/q)
        return {"bound":"gaussian", "proved":False, "photons_required":N,
                "WARNING":"ESCA Remark 18.5: this sharper bound is NOT proved "
                          "for adapted integrands. Do NOT certify with it.",
                "q_target":q, "delta_rel":delta_rel}
    raise Refusal("bound must be doob|gaussian")

def dose_from_photons(N:float, cell_nm:float, lam_nm:float=13.5) -> float:
    e = H_PLANCK*C_LIGHT/(lam_nm*1e-9)
    return N*e*1e3/(cell_nm*cell_nm*1e-14)*1e0*1e-14*1e14/1e14*1e0 if False else \
           N*e/(cell_nm*cell_nm*1e-18)/1e4*1e3

def dose_audit(cell_nm:float=5.0, delta_rel:float=0.5, q:float=1e-9,
               lam_nm:float=13.5) -> Dict[str,Any]:
    d = photons_for_q(q, delta_rel, "doob")
    g = photons_for_q(q, delta_rel, "gaussian")
    e = H_PLANCK*C_LIGHT/(lam_nm*1e-9)
    def dose(N): return N*e/( (cell_nm*1e-9)**2 )/10.0   # J/m^2 -> mJ/cm^2
    return {"doob":{**d,"dose_mJ_cm2":dose(d["photons_required"])},
            "gaussian":{**g,"dose_mJ_cm2":dose(g["photons_required"])},
            "photon_ratio_doob_over_gauss":
                d["photons_required"]/max(g["photons_required"],1e-30),
            "certifiable_bound":"doob",
            "IMPACT":"the unproved Gaussian bound understates the required "
                     "dose by ~2e7 at q=1e-9"}

def delta_min_isodiametric(n:int=3, kappa:float=2.0, a_min:float=0.01) -> float:
    d = n-1
    om = math.pi**(d/2)/math.gamma(d/2+1)
    return (1.0/kappa)*(a_min/om)**(1.0/d)

# =============================================================================
# §4. C4 — COMPLEX FISHER (2n x 2n REAL)
# =============================================================================
def complex_fisher(B:np.ndarray, sigma:float=1e-3) -> Dict[str,Any]:
    """
    y = B c + n, c complex, n circular complex Gaussian with E|n|^2 = sigma^2.
    Real parameter theta = (Re c, Im c). Fisher = (2/sigma^2)[[ReG,-ImG],[ImG,ReG]].
    """
    G = B.conj().T@B
    n = B.shape[1]
    R, I = G.real, G.imag
    Fm = (2.0/sigma**2)*np.block([[R, -I],[I, R]])
    ev = np.maximum(np.linalg.eigvalsh(Fm), 0.0)
    top = ev[-1] if len(ev) else 0.0
    rank = int(np.sum(ev > top*1e-10))
    C = np.linalg.pinv(Fm)
    d = np.sqrt(np.maximum(np.diag(C), 0.0))
    corr = np.zeros_like(C)
    ok = np.outer(d,d) > 0
    corr[ok] = C[ok]/np.outer(d,d)[ok]
    off = corr[np.triu_indices(2*n,1)] if 2*n > 1 else np.array([0.0])
    # the WRONG n x n complex-Gram rank, for contrast
    Gc = G.real/sigma**2
    evc = np.maximum(np.linalg.eigvalsh(Gc),0.0)
    rank_wrong = int(np.sum(evc > (evc[-1] if len(evc) else 0)*1e-10))
    return {"n_complex_params":n, "n_real_params":2*n,
            "fisher_shape":list(Fm.shape), "rank":rank,
            "full_rank":rank == 2*n,
            "rank_wrong_nxn":rank_wrong,
            "std_errors":d.tolist(),
            "max_offdiag_correlation":float(np.max(np.abs(off))),
            "ill_conditioned":float(np.max(np.abs(off))) > 0.95,
            "jointly_identifiable":rank == 2*n and
                                   float(np.max(np.abs(off))) < 0.95,
            "formula":"(2/sigma^2)[[ReG,-ImG],[ImG,ReG]]"}

# =============================================================================
# §5. C5 — SIGMA ESTIMATION
# =============================================================================
def estimate_sigma(y:np.ndarray) -> Dict[str,Any]:
    """MAD of the second difference / sqrt(6) (robust to a smooth signal)."""
    y = np.asarray(y,float)
    if len(y) < 8:
        return {"sigma":float("nan"),"method":"insufficient","n":len(y)}
    d2 = y[2:]-2*y[1:-1]+y[:-2]
    mad = float(np.median(np.abs(d2-np.median(d2))))
    sig = 1.4826*mad/math.sqrt(6.0)
    return {"sigma":max(sig,1e-12),"method":"MAD(2nd difference)/sqrt(6)",
            "n":len(y),"robust_to_smooth_signal":True}

def subsample_ci(t, y, stat:str="mean", b:Optional[int]=None,
                 conf:float=0.95) -> Dict[str,Any]:
    """Politis-Romano with the DESIGN-BASED rate (sqrt(n) or sqrt(S_tt))."""
    t=np.asarray(t,float); y=np.asarray(y,float); n=len(y)
    def th_rate(tt,yy):
        if stat=="mean":
            return (float(yy.mean()) if len(yy) else float("nan"),
                    math.sqrt(max(len(yy),1)))
        tc=tt-tt.mean(); Stt=float(tc@tc)
        return (float(tc@(yy-yy.mean()))/Stt if Stt>0 else 0.0,
                math.sqrt(max(Stt,1e-30)))
    th,tau = th_rate(t,y)
    if n < 8:
        return {"status":MODE_E,"estimate":th,"lo":th,"hi":th,"n":n}
    b = b or int(max(3,min(round(n**(1/3)),n//2)))
    nb = n-b+1
    if nb < 4: return {"status":MODE_E,"estimate":th,"lo":th,"hi":th,"n":n}
    dev=np.array([th_rate(t[i:i+b],y[i:i+b])[0]*th_rate(t[i:i+b],y[i:i+b])[1]
                  for i in range(nb)])-th*tau
    a=1-conf
    lo=th-float(np.quantile(dev,1-a/2))/tau; hi=th-float(np.quantile(dev,a/2))/tau
    if lo>hi: lo,hi=hi,lo
    return {"status":MODE_CERTIFIED,"stat":stat,"estimate":th,"lo":lo,"hi":hi,
            "width":hi-lo,"n":n,"b":b,
            "rate":"sqrt(n)" if stat=="mean" else "sqrt(S_tt)"}

# =============================================================================
# §6. C6 — SMOOTH RESIST + TORCH DIFFERENTIABLE AERIAL
# =============================================================================
def smooth_cd(intensity:Tensor, threshold:float, dx:float,
              tau:float=0.02) -> Tensor:
    """
    Differentiable printed CD. A HARD threshold has zero derivative, so any
    gradient through it is identically zero (the v2 ILT bug).
    """
    return (torch.sigmoid((intensity-threshold)/tau)*dx).sum(-1)

def torch_aerial(amps:Tensor, freqs:Tensor, x:Tensor,
                 alpha:Tensor, gamma:Tensor, pol:str="TM",
                 defocus_nm:float=0.0, lam:float=13.5) -> Tensor:
    """
    Factorised vector Abbe, O(N*n_x). Differentiable in `amps` (complex).
      TE = |sum a_i e^{i phi_i}|^2
      TM = |sum a_i gamma_i e^{i phi_i}|^2 + |sum a_i alpha_i e^{i phi_i}|^2
    """
    A = amps
    if defocus_nm != 0.0:
        A = A*torch.exp(1j*PI*defocus_nm*lam*freqs**2)
    PH = torch.exp(2j*PI*x.unsqueeze(-1)*freqs.unsqueeze(0))
    if pol == "TE":
        Fsum = PH@A
        return (Fsum.abs()**2)
    Fg = PH@(A*gamma.to(A.dtype)); Fa = PH@(A*alpha.to(A.dtype))
    return Fg.abs()**2 + Fa.abs()**2

# =============================================================================
# §7. OPMC with the THEOREM constants + Doob no-Zeno
# =============================================================================
def opmc_L(n:int, alpha:float=0.05) -> float:
    return math.log(10.0*math.e*max(n,2)**3/alpha)

def opmc_dp(y, ell:int, beta:float) -> Dict[str,Any]:
    y=np.asarray(y,float); n=len(y)
    if not (1<=ell<=n): raise Refusal("1 <= ell <= n")
    s1=np.concatenate([[0.],np.cumsum(y)]); s2=np.concatenate([[0.],np.cumsum(y*y)])
    def sse(a,b):
        m=b-a
        if m<=0: return 0.0
        t1=s1[b]-s1[a]; t2=s2[b]-s2[a]
        return max(float(t2-t1*t1/m),0.0)
    INF=float("inf"); D=np.full(n+1,INF); prev=np.full(n+1,-1,int); D[0]=-beta
    for b in range(ell,n+1):
        best,arg=INF,-1
        for a in range(0,b-ell+1):
            if not np.isfinite(D[a]): continue
            v=D[a]+sse(a,b)+beta
            if v<best: best,arg=v,a
        D[b]=best; prev[b]=arg
    cps=[]; b=n
    while b>0:
        a=int(prev[b])
        if a<=0: break
        cps.append(a); b=a
    cps.reverse()
    return {"boundaries":cps,"K_hat":len(cps),"cost":float(D[n])}

def opmc_certified(y, ell:int, sigma:Optional[float]=None,
                   alpha:float=0.05) -> Dict[str,Any]:
    """Thm 7.5: beta=32 sigma^2 L; kappa^2 delta >= 1e5 sigma^2 L (K+1)^2."""
    y=np.asarray(y,float); n=len(y)
    est = estimate_sigma(y) if sigma is None else {"sigma":sigma,"method":"supplied"}
    sig = float(est["sigma"])
    if not np.isfinite(sig) or sig <= 0:
        return {"status":MODE_E,"reason":"sigma not estimable","boundaries":[]}
    L=opmc_L(n,alpha); beta=32*sig*sig*L
    r=opmc_dp(y,ell,beta); bnds=[0]+r["boundaries"]+[n]
    means=[float(y[bnds[i]:bnds[i+1]].mean()) for i in range(len(bnds)-1)]
    jumps=[abs(means[i+1]-means[i]) for i in range(len(means)-1)]
    kappa=min(jumps) if jumps else 0.0
    spac=[bnds[i+1]-bnds[i] for i in range(len(bnds)-1)]
    delta=min(spac) if spac else n; K=r["K_hat"]
    lhs=kappa*kappa*delta; rhs=1e5*sig*sig*L*(K+1)**2
    dwell=(delta>=8) and (delta/2 < ell <= 3*delta/4)
    ok=(lhs>=rhs) and dwell
    return {**r,"sigma_used":sig,"sigma_source":est["method"],
            "kappa_min":kappa,"delta_min":delta,"L":L,
            "snr_lhs":lhs,"snr_rhs_THEOREM":rhs,"snr_ok":lhs>=rhs,
            "dwell_ok":dwell,
            "radius":46*sig*sig*L/max(kappa*kappa,1e-30) if ok else None,
            "status":MODE_CERTIFIED if ok else MODE_E}

def no_zeno_certificate(delta:float,B0:float,G0:float) -> Dict[str,Any]:
    e1=delta/(2*B0) if B0>0 else float("inf")
    e2=delta*delta/(8*G0*G0) if G0>0 else float("inf")
    eps0=min(e1,e2)
    if not math.isfinite(eps0) or eps0<=0: raise Refusal("degenerate bounds")
    q=4*G0*G0*eps0/(delta*delta)
    return {"eps0":eps0,"q0":q,"q0_le_half":q<=0.5+1e-12,"certified":q<1.0,
            "HORIZON_TRUNCATION":"REMOVED (K8)","theorem":"Thm 18.6"}

SURGERY = {
 "closed_surface": {         # chi of the closed 2D boundary; Delta chi = +-2
   "N":(1,0,1,2),"A":(-1,0,-1,-2),"B":(-1,0,-1,-2),
   "M":(1,0,1,2),"H":(0,2,0,-2),"P":(0,-2,0,2)},
 "solid_3manifold": {        # chi of the SOLID; Delta chi = +-1
   "N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "filament_graph": {         # 1D graph; Delta chi = +-1
   "N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"H":(0,1,0,-1),"P":(0,-1,0,1)},
 "pixel_2d_foreground": {    # 2D cubical foreground; Delta chi_2D = +-1
   "N":(1,0,0,1),"A":(-1,0,0,-1),"B":(-1,0,0,-1),
   "M":(1,0,0,1),"hole_open":(0,1,0,-1),"hole_close":(0,-1,0,1)},
}

def classify_surgery(db0,db1,db2,dchi,convention:str) -> Dict[str,Any]:
    if convention not in SURGERY:
        raise Refusal(f"convention must be one of {list(SURGERY)}")
    tbl=SURGERY[convention]; sig=(db0,db1,db2,dchi)
    return {"signature":sig,"candidates":[o for o,v in tbl.items() if v==sig],
            "convention":convention,
            "chi_convention":{
              "closed_surface":"chi of the closed boundary surface (+-2)",
              "solid_3manifold":"chi of the SOLID (+-1); chi(dM)=2chi(M)",
              "filament_graph":"chi of a 1D graph (+-1)",
              "pixel_2d_foreground":"chi of the 2D cubical foreground (+-1)"}[convention],
            "annihilation_present":"A" in tbl}

# =============================================================================
# §8. ENERGY / COST / FSDP
# =============================================================================
def energy_accounting(TDP_W:float, PFLOPS:float,
                      claimed_fJ:float) -> Dict[str,Any]:
    sysJ = TDP_W/(PFLOPS*1e15); clJ = claimed_fJ*1e-15
    return {"system_pJ_per_OP":sysJ*1e12,"claimed_fJ_per_OP":claimed_fJ,
            "ratio":sysJ/max(clJ,1e-30),
            "declaration_required":"array_only | system_level",
            "certifiable":False}

@dataclass
class CostConfig:
    n_params:int; n_layers:int; d_model:int; seq_len:int
    batch:int=1; n_gpu:int=8; bytes_per_elem:int=2
    checkpoint:bool=True; flash:bool=True; fsdp:bool=True
    optim_8bit:bool=False; zero_stage:int=3

def memory_accounting(c:CostConfig) -> Dict[str,Any]:
    P,L,d,s,b,N=(c.n_params,c.n_layers,c.d_model,c.seq_len,c.batch,c.n_gpu)
    e=c.bytes_per_elem
    ob=2*P if c.optim_8bit else 8*P
    ms=2*P+2*P+4*P+ob
    shard=N if (c.fsdp and c.zero_stage==3) else 1
    dense=s*b*d*34*e/2; attn_naive=5*s*s*b*d*e/2
    attn=0 if c.flash else attn_naive
    per=dense+attn
    act=L*(s*b*d*e)+per if c.checkpoint else L*per
    base=ms+L*(dense+attn_naive)
    return {"model_states_total_GB":ms/1e9,
            "per_gpu_total_GB":(ms/shard+act)/1e9,
            "baseline_per_gpu_GB":base/1e9,
            "reduction_factor":base/max(ms/shard+act,1),
            "STATUS":"ARITHMETIC IDENTITY — not a measured benchmark"}

def init_dist():
    import os, torch.distributed as dist
    if "RANK" not in os.environ:
        return {"rank":0,"world":1,"local_rank":0,"distributed":False}
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    lr_=int(os.environ.get("LOCAL_RANK",0))
    if torch.cuda.is_available(): torch.cuda.set_device(lr_)
    return {"rank":dist.get_rank(),"world":dist.get_world_size(),
            "local_rank":lr_,"distributed":True}

def wrap_fsdp(model:nn.Module, blocks:set, bf16=True, sharding="full",
              min_params=10_000):
    import torch.distributed as dist, functools
    info={"fsdp":False}
    if not dist.is_initialized():
        info["reason"]="single process"; return model,info
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardingStrategy,MixedPrecision,BackwardPrefetch)
    from torch.distributed.fsdp.wrap import (transformer_auto_wrap_policy,
                                             size_based_auto_wrap_policy)
    strat={"full":ShardingStrategy.FULL_SHARD,
           "shard_grad":ShardingStrategy.SHARD_GRAD_OP,
           "no_shard":ShardingStrategy.NO_SHARD}[sharding]
    dt=torch.bfloat16 if bf16 else torch.float32
    pol=(functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=set(blocks))
         if blocks else functools.partial(size_based_auto_wrap_policy,
                                          min_num_params=min_params))
    model=FSDP(model,auto_wrap_policy=pol,
        mixed_precision=MixedPrecision(param_dtype=dt,reduce_dtype=dt,buffer_dtype=dt),
        sharding_strategy=strat,backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=True,limit_all_gathers=True,
        device_id=torch.cuda.current_device() if torch.cuda.is_available() else None,
        use_orig_params=True)
    info.update(fsdp=True,use_orig_params=True)
    return model,info

def build_optimizer(model:nn.Module, lr:float, wd:float=0.01,
                    optim_8bit=False, fused=True):
    ps=[p for p in model.parameters() if p.requires_grad]
    if optim_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(ps,lr=lr,weight_decay=wd),"AdamW8bit"
        except ImportError: pass
    if fused and torch.cuda.is_available():
        try: return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,fused=True),"AdamW(fused)"
        except (RuntimeError,TypeError): pass
    return torch.optim.AdamW(ps,lr=lr,weight_decay=wd,foreach=True),"AdamW(foreach)"

def make_scaler(enabled:bool, device_type:str="cuda"):
    """C12: torch.amp API (torch.cuda.amp.GradScaler is deprecated >=2.4)."""
    try: return torch.amp.GradScaler(device_type, enabled=enabled)
    except (AttributeError,TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)

def verify_grads(module:nn.Module,name="model") -> Dict[str,Any]:
    gs=[p.grad for p in module.parameters() if p.grad is not None]
    n=sum(1 for _ in module.parameters())
    return {"name":name,"n_tensors":n,"n_with_grad":len(gs),
            "all_finite":bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs),
            "coverage":len(gs)/max(n,1)}

def scan_module_bypass(path:str) -> Dict[str,Any]:
    import re
    src=Path(path).read_text(errors="replace")
    hits=re.findall(r"\.\s*module\s*\(",src)
    return {"clean":len(hits)==0,"n_occurrences":len(hits)}

# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*76); print(f"  ESCA LITHO CORE v{VERSION} — self-test"); print("="*76)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n[C1] RLS SIGN")
    r=rls_constancy_check()
    print(f"      Z spread correct={r['Z_correct_spread']:.2e} v2={r['Z_v2_spread']:.2e}")
    rep("Z CONSTANT with the correct formula", r["correct_constant"])
    rep("Z NOT constant with v2", r["v2_not_constant"])
    rep("LWR at 8nm is WORSE than at 16nm (correct)",
        r["lwr_at_8nm_over_16nm_correct"] > 2.0,
        f"{r['lwr_at_8nm_over_16nm_correct']:.3f}x")
    rep("v2 says LWR IMPROVES (wrong)", r["lwr_at_8nm_over_16nm_v2"] < 0.5,
        f"{r['lwr_at_8nm_over_16nm_v2']:.3f}x")

    print("\n[C2] ZERNIKE")
    rho=np.array([0.,0.5,1.0])
    rep("R_2^0 = 2rho^2-1", np.allclose(zernike_radial_nm(2,0,rho),2*rho**2-1))
    rep("R_4^0 = 6rho^4-6rho^2+1",
        np.allclose(zernike_radial_nm(4,0,rho),6*rho**4-6*rho**2+1))
    rep("R_3^1 = 3rho^3-2rho",
        np.allclose(zernike_radial_nm(3,1,rho),3*rho**3-2*rho))
    n7,m7=noll_to_nm(7)
    v2=zernike_wrong_v2(7,rho); v3=zernike_radial_nm(n7,m7,rho)
    print(f"      j=7 -> (n,m)=({n7},{m7}); v2 gives piston={v2.tolist()}")
    rep("v2 j=7 is WRONG (returns piston)", np.allclose(v2,1.0))
    rep("v3 j=7 is NOT piston", not np.allclose(v3,1.0))

    print("\n[C3] DOOB vs GAUSSIAN")
    da=dose_audit()
    print(f"      q=1e-9,c=0.5: Doob N={da['doob']['photons_required']:.3e} "
          f"Gauss N={da['gaussian']['photons_required']:.3e}")
    rep("Doob is PROVED", da["doob"]["proved"])
    rep("Gaussian is NOT proved", not da["gaussian"]["proved"])
    rep("Doob needs > 1e6x more photons", da["photon_ratio_doob_over_gauss"] > 1e6,
        f"{da['photon_ratio_doob_over_gauss']:.2e}x")
    rep("Doob q reproduces target",
        abs(doob_defect(da["doob"]["photons_required"],0.5)-1e-9) < 1e-18)

    print("\n[C4] COMPLEX FISHER")
    rng=np.random.default_rng(0)
    B=rng.normal(size=(40,3))+1j*rng.normal(size=(40,3))
    f=complex_fisher(B)
    rep("Fisher is 2n x 2n", f["fisher_shape"]==[6,6])
    rep("full rank on distinct columns", f["full_rank"])
    Bc=np.column_stack([B[:,0],B[:,0]])
    f2=complex_fisher(Bc)
    rep("collinear -> rank deficient", not f2["full_rank"])
    Br=rng.normal(size=(40,2)).astype(complex)   # purely REAL B
    fr=complex_fisher(Br)
    print(f"      real B: 2n rank={fr['rank']} vs nxn rank={fr['rank_wrong_nxn']}")
    rep("real B: 2n Fisher sees BOTH real and imag blocks",
        fr["rank"] == 2*fr["rank_wrong_nxn"])

    print("\n[C5] SIGMA ESTIMATION")
    t=np.arange(300,dtype=float)
    y=0.01*t+rng.normal(0,0.3,300)
    e=estimate_sigma(y)
    print(f"      estimated sigma={e['sigma']:.4f} (true 0.30)")
    rep("sigma estimated within 40%", abs(e["sigma"]-0.3)/0.3 < 0.4)
    c=opmc_certified(np.concatenate([np.zeros(120),np.full(120,4.)]),40)
    rep("OPMC estimates sigma rather than asserting it",
        c["sigma_source"].startswith("MAD"))
    rep("OPMC uses the THEOREM separation","snr_rhs_THEOREM" in c)

    print("\n[C6] SMOOTH RESIST GRADIENT")
    I=torch.linspace(0,1,128).unsqueeze(0).clone().requires_grad_(True)
    hard=(I>=0.3).float().sum(-1)
    soft=smooth_cd(I,0.3,1/128)
    gh=torch.autograd.grad(hard.sum(),I,retain_graph=True,allow_unused=True)[0]
    gs=torch.autograd.grad(soft.sum(),I)[0]
    rep("HARD threshold gradient is ZERO (v2 ILT bug)",
        gh is None or float(gh.abs().sum())==0.0)
    rep("SMOOTH resist gradient is NONZERO", float(gs.abs().sum()) > 0,
        f"|grad|={float(gs.abs().sum()):.4f}")

    print("\n[C7] SURGERY CONVENTIONS")
    cs=classify_surgery(1,0,0,1,"pixel_2d_foreground")
    rep("2D split (+1,+1) MATCHES the pixel table", len(cs["candidates"])>0,
        str(cs["candidates"]))
    b=False
    try: classify_surgery(1,0,0,1,"closed_surface")
    except Exception: b=True
    cs2=classify_surgery(1,0,0,1,"closed_surface")
    rep("2D split (+1,+1) does NOT match closed_surface (v2 bug)",
        len(cs2["candidates"])==0)
    rep("annihilation A present in every convention",
        all(classify_surgery(0,0,0,0,k)["annihilation_present"] for k in SURGERY))
    rep("closed_surface H has Db1=+2",
        classify_surgery(0,2,0,-2,"closed_surface")["candidates"]==["H"])

    print("\n[C8] energy + no-Zeno + cost")
    ea=energy_accounting(450.,152.,2.60)
    rep("array vs system ratio > 100x", ea["ratio"] > 100, f"{ea['ratio']:.0f}x")
    nz=no_zeno_certificate(1.,2.,.5)
    rep("Doob q0 <= 1/2", nz["q0_le_half"])
    m=memory_accounting(CostConfig(1_000_000_000,48,1280,1024))
    rep("16P identity", abs(m["model_states_total_GB"]-16.0) < 1e-6)
    rep("reduction > 8x", m["reduction_factor"] > 8.0)
    rep("no reducer bypass here", scan_module_bypass(__file__)["clean"])
    print("\n"+"="*76)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*76)
    return ok

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","rls","zernike","dose","fisher","surgery"])
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": raise SystemExit(0 if self_test() else 1)
    out={}
    if a.cmd=="rls": out=rls_constancy_check()
    elif a.cmd=="zernike":
        rho=np.linspace(0,1,5)
        out={str(j):{"nm":noll_to_nm(j),"R":zernike_radial(j,rho).tolist(),
                     "v2":zernike_wrong_v2(j,rho).tolist()} for j in range(1,12)}
    elif a.cmd=="dose": out=dose_audit()
    elif a.cmd=="surgery": out={k:SURGERY[k] for k in SURGERY}
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
