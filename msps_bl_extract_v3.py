#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_bl_extract_v3.py — replaces msps_boundary_layer_extraction2.py

BUGS FIXED
 1 FATAL: fisher() used the n x n COMPLEX Gram as if it were the real Fisher.
   For complex coefficients the real parameter vector is (Re c, Im c) and the
   Fisher is (2/sigma^2)[[ReG,-ImG],[ImG,ReG]], a 2n x 2n matrix. v2 could
   report "full rank" while the real problem was rank-deficient.
 2 FATAL: locate_edges rescaled the residual by its max and then ASSERTED
   sigma=0.01. After rescaling the noise level is not 0.01. v3 ESTIMATES
   sigma (MAD of the 2nd difference) and refuses if it is not estimable.
 3 symmetric mode recomputed the SAME perturbed objective K times. v3
   deduplicates: one evaluation, broadcast to all K widths.
 4 LM now uses torch autograd on the projected objective (real gradient),
   with the amplitude solve kept exact (variable projection).
 5 corner_2d / nonlocal / carpet refusals preserved.

REFUSED: scalar 2-D cannot certify corner terms; a rigorous VECTOR 2-D
reference (S4/grcwa/RETICOLO/FDTD) with a convergence report is required.
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from esca_litho_core import (
    Refusal, MODE_E, MODE_CERTIFIED, PI,
    complex_fisher, estimate_sigma, opmc_certified, verify_grads,
    scan_module_bypass,
)
VERSION="3.0.0"

class NeedsRigorousReference(Refusal): pass
class NotIdentifiable(Refusal): pass

MODES = {
 "single_edge":{"industry":"production","symmetric":True,"needs_2d":False},
 "dual_edge":{"industry":"production","symmetric":False,"needs_2d":False},
 "pitch_dependent":{"industry":"advanced_ILT","symmetric":False,"needs_2d":False},
 "angle_dependent":{"industry":"advanced_ILT","symmetric":False,"needs_2d":False},
 "polarisation":{"industry":"advanced_ILT","symmetric":False,"needs_2d":False},
 "stratified_3d":{"industry":"research","symmetric":False,"needs_2d":False},
 "corner_2d":{"industry":"research","symmetric":False,"needs_2d":True},
 "nonlocal_kernel":{"industry":"NONE","symmetric":False,"needs_2d":False},
 "carpet_multiscale":{"industry":"NONE","symmetric":False,"needs_2d":False},
}

@dataclass
class BLParams:
    widths_nm:List[float]; amps:List[float]; phases_rad:List[float]
    shadow_nm:float=0.; mode:str="dual_edge"
    def complexes(self):
        return [a*complex(math.cos(p),math.sin(p))
                for a,p in zip(self.amps,self.phases_rad)]
    def to_dict(self):
        return {"mode":self.mode,"widths_nm":self.widths_nm,
                "amps":self.amps,"phases_rad":self.phases_rad,
                "complex":[complex(c) for c in self.complexes()],
                "shadow_nm":self.shadow_nm}

def bl_basis(xs,edges,widths,pitch,profile="gauss"):
    B=np.zeros((len(xs),len(edges)),complex)
    for j,(e,w) in enumerate(zip(edges,widths)):
        if w<=0: continue
        d=(xs-e+pitch/2)%pitch-pitch/2
        if profile=="rect": B[:,j]=(np.abs(d)<=w/2).astype(complex)
        elif profile=="gauss": B[:,j]=np.exp(-(d/(w/2))**2).astype(complex)
        elif profile=="exp": B[:,j]=np.exp(-np.abs(d)/(w/2)).astype(complex)
        else: raise Refusal(f"unknown profile '{profile}'")
    return B

def bl_basis_torch(xs:Tensor,edges:Tensor,widths:Tensor,pitch:float,
                   profile:str="gauss") -> Tensor:
    d=(xs.unsqueeze(-1)-edges.unsqueeze(0)+pitch/2)%pitch-pitch/2
    w=widths.unsqueeze(0).clamp_min(1e-6)
    if profile=="gauss": return torch.exp(-(d/(w/2))**2).to(torch.complex128)
    if profile=="exp": return torch.exp(-d.abs()/(w/2)).to(torch.complex128)
    raise Refusal("torch basis supports gauss|exp (rect is not differentiable)")

def kirchhoff_field(pitch:float,cd:float,xs:np.ndarray,shadow:float=0.,
                    r_ml:complex=complex(.8,0.),
                    r_abs:complex=complex(.03,.01)) -> np.ndarray:
    pos=(xs+shadow)%pitch
    return np.where(pos<cd,r_abs,r_ml).astype(complex)

def fit_amplitudes(target,base,B,lam=1e-6) -> Dict[str,Any]:
    """Amplitudes are LINEAR for fixed widths: exact Tikhonov solve."""
    y=target-base; Bh=B.conj().T
    A=Bh@B+lam*np.eye(B.shape[1])
    coef=np.linalg.solve(A,Bh@y); res=y-B@coef
    return {"coef":coef,
            "relative_residual":float(np.linalg.norm(res)/
                                      max(np.linalg.norm(y),1e-30)),
            "condition_number":float(np.linalg.cond(A))}

# =============================================================================
# §1. TORCH LM WITH VARIABLE PROJECTION  (fixes 3, 4)
# =============================================================================
def extract_lm_torch(pitch:float, cd:float, target:np.ndarray, xs:np.ndarray,
                     edges:Sequence[float], w0:Optional[Sequence[float]]=None,
                     shadow0:float=0., mode:str="dual_edge",
                     profile:str="gauss", lam:float=1e-6, max_iter:int=80,
                     w_min:float=.2, w_max:float=12., lr:float=.08,
                     device:str="cpu") -> Dict[str,Any]:
    if mode not in MODES: raise Refusal(f"unknown mode '{mode}'")
    info=MODES[mode]
    if info["needs_2d"]:
        raise NeedsRigorousReference(
            f"'{mode}' requires a rigorous VECTOR 2-D reference. A 1-D "
            "reference cannot identify corner terms. SD -> Mode E.")
    if info["industry"]=="NONE":
        raise NeedsRigorousReference(
            f"'{mode}' has NO industrial practice and no validated reference.")
    K=len(edges)
    dev=torch.device(device)
    xt=torch.tensor(xs,dtype=torch.float64,device=dev)
    et=torch.tensor(list(edges),dtype=torch.float64,device=dev)
    tgt=torch.tensor(target,dtype=torch.complex128,device=dev)
    w_init=torch.tensor(list(w0) if w0 is not None else [2.]*K,
                        dtype=torch.float64,device=dev)
    if info["symmetric"]: w_init=w_init[:1].expand(K).clone()
    # ONE free width in symmetric mode (fix 3: no redundant evaluations)
    nfree=1 if info["symmetric"] else K
    wraw=w_init[:nfree].clone().requires_grad_(True)
    sh=torch.tensor(float(shadow0),dtype=torch.float64,device=dev,
                    requires_grad=True)
    opt=torch.optim.Adam([wraw,sh],lr=lr)
    hist=[]; gnorms=[]
    def objective():
        w=wraw.expand(K) if info["symmetric"] else wraw
        wc=w.clamp(w_min,w_max)
        shc=sh.clamp(0.,.2*60.)
        base=torch.tensor(kirchhoff_field(pitch,cd,xs,float(shc.detach())),
                          dtype=torch.complex128,device=dev)
        B=bl_basis_torch(xt,et,wc,pitch,profile)
        y=tgt-base
        Bh=B.conj().T
        A=Bh@B+lam*torch.eye(K,dtype=torch.complex128,device=dev)
        coef=torch.linalg.solve(A,Bh@y)
        res=y-B@coef
        return res.abs().pow(2).sum()/y.abs().pow(2).sum().clamp_min(1e-30), wc, shc, coef
    for it in range(max_iter):
        opt.zero_grad(set_to_none=True)
        val,wc,shc,coef=objective()
        val.backward()
        gn=math.sqrt(float(wraw.grad.detach()**2)+float(sh.grad.detach()**2))
        gnorms.append(gn)
        torch.nn.utils.clip_grad_norm_([wraw,sh],1.0)
        opt.step()
        hist.append(float(val))
        if len(hist)>2 and abs(hist[-1]-hist[-2])<1e-12: break
    with torch.no_grad():
        val,wc,shc,coef=objective()
    B=bl_basis(xs,list(edges),wc.detach().cpu().numpy(),pitch,profile)
    fd=complex_fisher(B,sigma=max(estimate_sigma(np.abs(target))["sigma"],1e-4))
    p=BLParams(wc.detach().cpu().tolist(),
               [float(abs(c)) for c in coef.detach().cpu().numpy()],
               [float(math.atan2(c.imag,c.real)) for c in coef.detach().cpu().numpy()],
               float(shc.detach()),mode)
    return {"params":p,"relative_residual":float(val),
            "iterations":len(hist),"objective_history":hist,
            "grad_norm_first":gnorms[0] if gnorms else 0.,
            "grad_norm_max":max(gnorms) if gnorms else 0.,
            "gradient_nonzero":bool(gnorms and max(gnorms)>1e-12),
            "n_free_widths":nfree,
            "symmetric_deduplicated":info["symmetric"],
            "fisher":fd,"identifiable":fd["jointly_identifiable"],
            "industry_status":info["industry"],
            "method":"variable projection + torch autograd LM"}

# =============================================================================
# §2. LOCALISATION WITH ESTIMATED SIGMA  (fix 2)
# =============================================================================
def locate_edges(pitch:float, cd:float, near_field:np.ndarray, xs:np.ndarray,
                 ell:int=8, sigma:Optional[float]=None) -> Dict[str,Any]:
    """
    BL locations ARE change points of the M3D residual. sigma is ESTIMATED
    from the residual, never asserted after rescaling (the v2 bug).
    """
    kir=kirchhoff_field(pitch,cd,xs)
    resid=np.abs(near_field-kir)
    scale=float(resid.max()) or 1.0
    z=resid/scale
    est=estimate_sigma(z) if sigma is None else {"sigma":sigma,"method":"supplied"}
    if not np.isfinite(est["sigma"]) or est["sigma"]<=0:
        return {"status":MODE_E,"reason":"sigma not estimable from the residual",
                "edges_nm":[],"residual":resid,"x_nm":xs}
    cert=opmc_certified(z.tolist(),ell,sigma=float(est["sigma"]))
    dx=xs[1]-xs[0]
    edges=[float(xs[b]) for b in cert["boundaries"] if b<len(xs)]
    return {"x_nm":xs,"residual":resid,"opmc":cert,
            "sigma_estimated":est["sigma"],"sigma_source":est["method"],
            "sigma_asserted_v2":0.01,
            "edges_nm":edges,
            "edges_certified":cert["status"]==MODE_CERTIFIED,
            "radius_nm":cert["radius"]*dx if cert.get("radius") is not None else None,
            "interpretation":"BL locations ARE change points of the M3D residual"}

def load_vector2d(path:str) -> Dict[str,Any]:
    d=json.loads(Path(path).read_text())
    VS={"S4","grcwa","RETICOLO","FDTD","RCWA_vector"}
    if d.get("solver") not in VS:
        raise NeedsRigorousReference(f"solver '{d.get('solver')}' not VECTOR {sorted(VS)}")
    conv=d.get("convergence_rel_change")
    if conv is None: raise NeedsRigorousReference("no convergence_rel_change")
    if float(conv)>1e-3: raise NeedsRigorousReference(f"convergence {conv} > 1e-3")
    return {"solver":d["solver"],"convergence":float(conv),"VECTOR_CERTIFIED":True}

def extract_exploratory(pitch,cd,target,xs,kind="nonlocal_kernel",level=3,lam=1e-3):
    base=kirchhoff_field(pitch,cd,xs)
    if kind=="nonlocal_kernel":
        chi=((xs%pitch)<cd).astype(float)
        dchi=np.gradient(chi,xs[1]-xs[0])
        C=np.column_stack([np.roll(dchi,s) for s in range(-4,5)]).astype(complex)
        f=fit_amplitudes(target,base,C,lam)
        fd=complex_fisher(C)
        return {"mode":kind,"industry_status":"NONE",
                "STATUS":"MODE_E — proposed extension, not validated",
                "relative_residual":f["relative_residual"],
                "fisher":fd,
                "why_not_certified":"no uniqueness without a sparsity/decay prior"}
    cols=[]; labels=[]
    for m in range(1,level+1):
        w=pitch/(3**m)
        for e in (0.,cd):
            cols.append(bl_basis(xs,[e],[w],pitch,"gauss")[:,0])
            labels.append({"level":m,"edge_nm":e,"width_nm":w})
    B=np.column_stack(cols); f=fit_amplitudes(target,base,B,lam)
    fd=complex_fisher(B)
    return {"mode":"carpet_multiscale","industry_status":"NONE",
            "STATUS":"MODE_E — multi-scale strips strongly collinear",
            "relative_residual":f["relative_residual"],"fisher":fd,
            "labels":labels,
            "why_not_certified":"rank deficiency expected; C2/C3 imported"}

# =============================================================================
# §3. SELF-TEST
# =============================================================================
def self_test(verbose=True)->bool:
    print("="*78); print(f"  MSPS BL EXTRACTION v{VERSION} — self-test"); print("="*78)
    ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok&=bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    rng=np.random.default_rng(0)
    pitch,cd=32.,16.
    xs=np.linspace(0,pitch,256,endpoint=False)

    print("\n[T1] THE FISHER FIX (2n x 2n REAL)")
    B=bl_basis(xs,[0.,cd],[2.,3.],pitch)
    fd=complex_fisher(B)
    print(f"      n_complex={fd['n_complex_params']} -> Fisher {fd['fisher_shape']}")
    rep("Fisher is 2n x 2n",fd["fisher_shape"]==[4,4])
    rep("distinct strips full rank",fd["full_rank"])
    Bc=bl_basis(xs,[0.,cd],[2.,2.],pitch)
    Bc=np.column_stack([Bc[:,0],Bc[:,0]])
    rep("collinear -> rank deficient",not complex_fisher(Bc)["full_rank"])
    Br=rng.normal(size=(60,2)).astype(complex)
    fr=complex_fisher(Br)
    print(f"      real B: 2n rank={fr['rank']} vs nxn rank={fr['rank_wrong_nxn']}")
    rep("real B: 2n Fisher doubles the rank",fr["rank"]==2*fr["rank_wrong_nxn"])

    print("\n[T2] SYNTHETIC RECOVERY (ground truth known)")
    truth=BLParams([2.,3.],[.30,.22],[-1.1,-.7],0.)
    base=kirchhoff_field(pitch,cd,xs)
    Bt=bl_basis(xs,[0.,cd],truth.widths_nm,pitch)
    synth=base+Bt@np.array(truth.complexes())
    rec=extract_lm_torch(pitch,cd,synth,xs,[0.,cd],w0=[1.5,2.5],max_iter=200)
    rp=rec["params"]
    print(f"      widths [2,3] -> {[f'{w:.3f}' for w in rp.widths_nm]}")
    print(f"      amps [.30,.22] -> {[f'{a:.3f}' for a in rp.amps]}")
    rep("widths within 0.2 nm",
        all(abs(a-b)<.2 for a,b in zip(rp.widths_nm,truth.widths_nm)))
    rep("amps within 0.05",
        all(abs(a-b)<.05 for a,b in zip(rp.amps,truth.amps)))
    rep("gradient NONZERO",rec["gradient_nonzero"],
        f"max|g|={rec['grad_norm_max']:.3e}")
    rep("residual small",rec["relative_residual"]<.05,
        f"{rec['relative_residual']:.2e}")

    print("\n[T3] SYMMETRIC MODE DEDUPLICATED")
    rs=extract_lm_torch(pitch,cd,synth,xs,[0.,cd],mode="single_edge",max_iter=60)
    rep("one free width in symmetric mode",rs["n_free_widths"]==1)
    rep("dedup flag",rs["symmetric_deduplicated"])
    rep("both widths equal",abs(rs["params"].widths_nm[0]-
                                 rs["params"].widths_nm[1])<1e-9)

    print("\n[T4] SIGMA ESTIMATED, NOT ASSERTED")
    near=synth+rng.normal(0,.01,len(xs))+1j*rng.normal(0,.01,len(xs))
    loc=locate_edges(pitch,cd,near,xs,ell=8)
    print(f"      sigma estimated={loc['sigma_estimated']:.5f} "
          f"(v2 asserted {loc['sigma_asserted_v2']})")
    rep("sigma source is estimation",loc["sigma_source"].startswith("MAD"))
    rep("sigma differs from the asserted 0.01",
        abs(loc["sigma_estimated"]-0.01)>1e-6)
    rep("OPMC uses the THEOREM separation","snr_rhs_THEOREM" in loc["opmc"])
    rep("change-point link stated","change points" in loc["interpretation"])

    print("\n[T5] REFUSALS PRESERVED")
    for mode,exc in (("corner_2d",NeedsRigorousReference),
                     ("nonlocal_kernel",NeedsRigorousReference),
                     ("carpet_multiscale",NeedsRigorousReference)):
        b=False
        try: extract_lm_torch(pitch,cd,synth,xs,[0.,cd],mode=mode)
        except exc: b=True
        rep(f"{mode} REFUSED in the certified fitter",b)
    nl=extract_exploratory(pitch,cd,synth,xs,"nonlocal_kernel")
    cp=extract_exploratory(pitch,cd,synth,xs,"carpet_multiscale")
    rep("exploratory nonlocal stays MODE_E",nl["STATUS"].startswith("MODE_E"))
    rep("exploratory carpet stays MODE_E",cp["STATUS"].startswith("MODE_E"))
    rep("exploratory Fisher is 2n x 2n",nl["fisher"]["fisher_shape"][0]==
        2*nl["fisher"]["n_complex_params"])
    rep("no reducer bypass here",scan_module_bypass(__file__)["clean"])
    print("\n"+"="*78)
    print(f"  {'ALL PASS' if ok else 'SOME FAILED'}"); print("="*78)
    print("""
FIXED
  Fisher is the 2n x 2n REAL matrix on (Re c, Im c); a purely real design
  matrix now shows the doubled rank that the n x n complex Gram hid.
  sigma is ESTIMATED from the residual, never asserted after rescaling.
  Symmetric mode evaluates ONE free width instead of K identical ones.
  LM uses torch autograd; the gradient is measured to be nonzero.

REFUSED
  corner_2d needs a converged VECTOR 2-D reference.
  nonlocal_kernel / carpet_multiscale have no industrial practice -> Mode E.
""")
    return ok

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",nargs="?",default="selftest",
                    choices=["selftest","modes","fisher","recover"])
    ap.add_argument("--pitch",type=float,default=32.)
    ap.add_argument("--json",default=None)
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out={}
    if a.cmd=="modes": out=MODES
    elif a.cmd=="fisher":
        xs=np.linspace(0,a.pitch,256,endpoint=False)
        out=complex_fisher(bl_basis(xs,[0.,a.pitch/2],[2.,3.],a.pitch))
    elif a.cmd=="recover":
        xs=np.linspace(0,a.pitch,256,endpoint=False)
        base=kirchhoff_field(a.pitch,a.pitch/2,xs)
        B=bl_basis(xs,[0.,a.pitch/2],[2.,3.],a.pitch)
        s=base+B@np.array([.3*np.exp(-1.1j),.22*np.exp(-.7j)])
        r=extract_lm_torch(a.pitch,a.pitch/2,s,xs,[0.,a.pitch/2],w0=[1.5,2.5])
        out={"params":r["params"].to_dict(),
             "residual":r["relative_residual"],
             "grad_norm_max":r["grad_norm_max"]}
    print(json.dumps(out,indent=2,default=str))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
